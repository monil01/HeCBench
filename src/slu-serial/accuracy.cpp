// Test-only independent sparse source model and full matrix-product residual.
#include <algorithm>
#include <sstream>
#include <fstream>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <iomanip>
#include "preprocess.h"
#include "numeric.cpp"
#include "source_arithmetic.hpp"

static void require(bool good,const char* what){if(!good)throw runtime_error(what);}
static bool bits(const vector<REAL>& a,const vector<REAL>& b) {
  return a.size()==b.size()&&!memcmp(a.data(),b.data(),4*a.size());
}
static unsigned find_row(const Symbolic_Matrix& a,unsigned col,unsigned row) {
  auto begin=a.sym_r_idx.begin()+a.sym_c_ptr[col],end=a.sym_r_idx.begin()+a.sym_c_ptr[col+1];
  auto found=lower_bound(begin,end,row);
  return found!=end&&*found==row?unsigned(found-a.sym_r_idx.begin()):a.nnz;
}
// Independent sparse column/event model, no production kernel/helper calls.
// Original source arithmetic is lifted verbatim; CSC incidence lookup replaces
// all producer team scratch, warps, lane broadcasts and launch code.
static vector<REAL> source_factor(const Symbolic_Matrix& a,const vector<REAL>& initial,bool perturb) {
  vector<REAL> v=initial;float pert=0;
  if(perturb) {
    float norm=0;for(unsigned c=0;c<a.n;++c){float sum=0;
      for(unsigned p=a.sym_c_ptr[c];p<a.sym_c_ptr[c+1];++p)sum+=abs(v[p]);
      if(sum>norm)norm=sum;}
    pert=3.45e-4*norm;
  }
  for(int level=0;level<a.num_lev;++level)
    for(int at=a.level_ptr[level];at<a.level_ptr[level+1];++at) {
      unsigned col=a.level_idx[at],diag=a.l_col_ptr[col];
      for(unsigned p=diag+1;p<a.sym_c_ptr[col+1];++p) {
        if(perturb&&abs(v[diag])<pert)v[diag]=pert;
        require(v[diag]!=0,"source model zero pivot");v[p]=source_divide(v[p],v[diag]);
      }
      for(unsigned entry=a.csr_diag_ptr[col]+1;entry<a.csr_r_ptr[col+1];++entry) {
        unsigned sub=a.csr_c_idx[entry],up=find_row(a,sub,col);
        require(up<a.nnz,"source incidence U entry");float upper=v[up];
        for(unsigned pos=a.sym_c_ptr[sub];pos<a.sym_c_ptr[sub+1];++pos)if(a.sym_r_idx[pos]>col) {
          unsigned lower=find_row(a,col,a.sym_r_idx[pos]);
          float value=lower==a.nnz?0.f:v[lower];
          v[pos]=source_update(v[pos],value,upper);
        }
      }
    }
  return v;
}

// Truly independent sparse L*U multiplication, long-double accumulation; no LU
// algorithm (dense or library) is used as production or mathematical validator.
static void residual(const Symbolic_Matrix& a,const vector<REAL>& initial) {
  vector<long double> product(a.n,0);long double worst=0;
  for(unsigned col=0;col<a.n;++col) {
    for(unsigned up=a.sym_c_ptr[col];up<=a.l_col_ptr[col];++up) {
      unsigned k=a.sym_r_idx[up];long double u=a.val[up];product[k]+=u;
      for(unsigned lp=a.l_col_ptr[k]+1;lp<a.sym_c_ptr[k+1];++lp)
        product[a.sym_r_idx[lp]]+=(long double)a.val[lp]*u;
    }
    for(unsigned p=a.sym_c_ptr[col];p<a.sym_c_ptr[col+1];++p) {
      unsigned row=a.sym_r_idx[p];long double diff=fabsl(product[row]-initial[p]);
      worst=max(worst,diff);require(diff<=1e-3L,"independent full sparse L*U entry residual");
      product[row]=0;
    }
    // All product support must be inside the predicted symbolic fill pattern.
    for(unsigned up=a.sym_c_ptr[col];up<=a.l_col_ptr[col];++up) {
      unsigned k=a.sym_r_idx[up];require(product[k]==0,"unpredicted U support");
      for(unsigned lp=a.l_col_ptr[k]+1;lp<a.sym_c_ptr[k+1];++lp)
        require(product[a.sym_r_idx[lp]]==0,"unpredicted LU support");
    }
  }
  cout<<"PASS independent FULL sparse L*U entry residual max_abs="<<setprecision(12)<<double(worst)<<endl;
}
static Symbolic_Matrix block_fixture(unsigned blocks,unsigned width,ostream& out) {
  unsigned n=blocks*width;
  vector<unsigned> row,ptr(1,0);vector<double> values;
  for(unsigned c=0;c<n;++c) {
    unsigned first=c/width*width;
    for(unsigned r=first;r<first+width;++r) {
      row.push_back(r);values.push_back(r==c?4.0+width:.03125*int((r+c)%5+1));
    }
    ptr.push_back(row.size());
  }
  Symbolic_Matrix a(n,out,out);a.fill_in(row.data(),ptr.data());a.csr();
  a.predictLU(row.data(),ptr.data(),values.data());a.leveling();return a;
}
static void fixtures() {
  ostringstream quiet;int tests=0;
  for(unsigned n:{1,2,16,17,34,66,130,258,300}) {
    Symbolic_Matrix a=block_fixture(1,n,quiet);vector<REAL> initial=a.val;
    vector<REAL> expected=source_factor(a,initial,false);
    LUonDevice(a,quiet,quiet,false);require(bits(a.val,expected),"all one-column/team/tail factor bits");
    residual(a,initial);++tests;
  }
  // All controller thresholds, 10353chunk boundary, 16stream boundary, both modes.
  for(unsigned blocks:{16,17,448,449,896,897,10354}) {
    for(bool perturb:{false,true}) {
      Symbolic_Matrix a=block_fixture(blocks,2,quiet);vector<REAL> initial=a.val;
      vector<REAL> expected=source_factor(a,initial,perturb);
      LUonDevice(a,quiet,quiet,perturb);require(bits(a.val,expected),"all controller thresholds/chunks/perturb factor bits");
      residual(a,initial);++tests;
    }
  }
  // Force every actual RL64/128/256 warp shape with >256 trailing rows, multiple
  // independent teams and source broadcast appearing in late32/256chunks.
  for(int threads:{64,128,256})for(bool perturb:{false,true}) {
    Symbolic_Matrix a=block_fixture(3,300,quiet);vector<REAL> initial=a.val;
    vector<REAL> expected=source_factor(a,initial,perturb);
    vector<REAL> scratch(size_t(a.n)*3,0);
    float norm=0;for(unsigned c=0;c<a.n;++c){float sum=0;for(unsigned p=a.sym_c_ptr[c];p<a.sym_c_ptr[c+1];++p)sum+=abs(initial[p]);norm=max(norm,sum);}
    float pert=3.45e-4*norm;
    for(int level=0;level<a.num_lev;++level) {
      int head=a.level_ptr[level],teams=a.level_ptr[level+1]-head;
      if(perturb)RL_perturb(teams,threads,a.sym_c_ptr.data(),a.sym_r_idx.data(),a.val.data(),a.l_col_ptr.data(),
        a.csr_r_ptr.data(),a.csr_c_idx.data(),a.csr_diag_ptr.data(),a.level_idx.data(),scratch.data(),a.n,head,0,pert);
      else RL(teams,threads,a.sym_c_ptr.data(),a.sym_r_idx.data(),a.val.data(),a.l_col_ptr.data(),
        a.csr_r_ptr.data(),a.csr_c_idx.data(),a.csr_diag_ptr.data(),a.level_idx.data(),scratch.data(),a.n,head,0);
      for(float x:scratch)require(x==0,"ALL team scratch cleared each phase");
    }
    require(bits(a.val,expected),"all RL64/128/256 team/warp/lane source exact");residual(a,initial);++tests;
  }
  // Closed pivot truth, including original positive perturbation of negative tiny pivot.
  for(bool perturb:{false,true}) {
    Symbolic_Matrix a=block_fixture(1,2,quiet);
    a.val={perturb?-1e-8f:4.f,.5f,.25f,.75f};vector<REAL> initial=a.val;
    auto expected=source_factor(a,initial,perturb);LUonDevice(a,quiet,quiet,perturb);
    require(bits(a.val,expected),"known pivot source exact");
    if(perturb)require(a.val[0]==float(3.45e-4)&&a.val[1]==.5f/a.val[0],"known positive tiny-pivot replacement");
    else require(a.val[0]==4&&a.val[1]==.125f&&a.val[2]==.25f&&a.val[3]==.71875f,"analytic2x2 LU truth");
    ++tests;
  }
  cout<<"PASS "<<tests<<" complete independent/source fixtures;all source launch thresholds/10353chunk/16streams/pivot/warp/lane/barrier modes"<<endl;
}

struct InputOwner {SNicsLU data{};double* ax=nullptr;unsigned *ai=nullptr,*ap=nullptr;
  ~InputOwner(){if(data.flag)NicsLU_Destroy(&data);free(ax);free(ai);free(ap);}};
static void check_full(char* matrix,const char* dump,bool perturb) {
  InputOwner owner;require(preprocess(matrix,&owner.data,&owner.ax,&owner.ai,&owner.ap)==0,"original full preprocess");
  ostringstream quiet;Symbolic_Matrix a(owner.data.n,quiet,quiet);
  a.fill_in(owner.ai,owner.ap);a.csr();a.predictLU(owner.ai,owner.ap,owner.ax);a.leveling();
  FILE* f=fopen(dump,"rb");require(f,"full export open");char magic[8];uint32_t header[2];
  require(fread(magic,1,8,f)==8&&!memcmp(magic,"SLUSER01",8)&&fread(header,4,2,f)==2,"full export header");
  require(header[0]==a.n&&header[1]==a.nnz,"all full symbolic dimensions");
  vector<REAL> initial(a.nnz),actual(a.nnz),x(a.n);
  require(fread(initial.data(),4,a.nnz,f)==a.nnz&&fread(actual.data(),4,a.nnz,f)==a.nnz&&fread(x.data(),4,a.n,f)==a.n&&fgetc(f)==EOF,"all full factor/solution record counts");
  require(fclose(f)==0&&bits(initial,a.val),"full actual starting matrix exact");
  vector<REAL> expected=source_factor(a,initial,perturb);
  require(bits(actual,expected),"EVERY full sparse factor FP32 bit source-exact");a.val=actual;
  if(!perturb)residual(a,initial);
  vector<REAL> rhs(a.n,1),reference_x=a.solve(&owner.data,rhs);
  require(bits(x,reference_x),"EVERY full raw source solution FP32 bit exact");
  for(REAL v:x)require(isfinite(v),"all solution values finite");
  // Independently apply the original unscaled MatrixMarket A to exported x.
  if(!perturb) {
    ifstream raw(matrix);string line;do{getline(raw,line);}while(!line.empty()&&line[0]=='%');
    unsigned rows,cols,count;istringstream shape(line);shape>>rows>>cols>>count;
    require(rows==a.n&&cols==a.n,"original residual shape");
    vector<long double> ax(a.n,0),rownorm(a.n,0);long double xn=0;
    for(REAL value:x)xn=max(xn,fabsl(value));
    for(unsigned p=0;p<count;++p){unsigned r,c;long double v;require(bool(raw>>r>>c>>v),"original matrix triplet");
      ax[r-1]+=v*x[c-1];rownorm[r-1]+=fabsl(v);}
    long double error=0,norm=0;
    for(unsigned r=0;r<a.n;++r){error=max(error,fabsl(ax[r]-1));norm=max(norm,rownorm[r]);}
    long double backward=error/(norm*xn+1);
    require(backward<=1e-3L,"independent original Ax=b backward residual");
    cout<<"PASS independent original Ax=b max_abs="<<double(error)<<" normalized_backward="<<double(backward)<<endl;
  }
  cout<<"PASS FULL source CPU exact factors="<<a.nnz<<" solution="<<a.n<<" and independent matrix-product residual"<<endl;
}
int main(int argc,char** argv) try {
  if(argc==1)fixtures();
  else {require((argc==4||argc==5)&&!strcmp(argv[1],"full"),"accuracy CLI");check_full(argv[2],argv[3],argc==5&&!strcmp(argv[4],"-p"));}
  return 0;
}catch(const exception& e){cerr<<"FAIL "<<e.what()<<endl;return 1;}
