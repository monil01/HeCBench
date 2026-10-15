#include "pipeline.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>
static unsigned long long checks=0,failures=0;
static void require(bool good,const char* label) {
  ++checks;if(!good&&++failures<=10)std::printf("FAIL %s\n",label);
}
int main() {
  for(int n:{4,5,9,17,33})for(int kind:{0,1,2}) {
    std::vector<float>M(size_t(n)*n);
    for(int row=0;row<n;++row)for(int col=0;col<n;++col) {
      if(kind==0)M[size_t(row)*n+col]=float((row*5+col*3)%9+1); // identical full neighborhoods, asymmetric values
      else if(kind==1)M[size_t(row)*n+col]=(row==2)?0.f:((row+2*col)%3?float((row*7+col)%9+1):0.f);
      else M[size_t(row)*n+col]=(row==col||col==(row+1)%n)?float(row%9+1):0.f;
    }
    std::vector<int>ptr={0},ind;std::vector<float>val;
    for(int row=0;row<n;++row){for(int col=0;col<n;++col)if(M[size_t(row)*n+col]!=0){ind.push_back(col);val.push_back(M[size_t(row)*n+col]);}ptr.push_back(ind.size());}
    int e=ind.size();Graph g{n,e,ptr.data(),ind.data(),val.data()};
    for(bool weighted:{true,false}) {
      std::vector<float>wi(e),ws(e),wj(e),work(n),fill(e),sf(e),sw(n),si(e),ss(e),sj(e);
      for(int physical=0;physical<3;++physical) {
        fill_stage(e,wj.data(),weighted,1);fill_stage(e,wi.data(),false,0);
        fill=wj;row_stage(g,wj.data(),work.data(),weighted);
        intersection_stage(g,wj.data(),work.data(),wi.data(),ws.data(),weighted);
        final_stage(g,wi.data(),ws.data(),wj.data());
        source_cpu(g,weighted,sf.data(),sw.data(),si.data(),ss.data(),sj.data());
        for(int row=0;row<n;++row)require(!std::memcmp(&work[row],&sw[row],4),"fixture source scan history bits");
        for(int j=0;j<e;++j){require(!std::memcmp(&fill[j],&sf[j],4),"fixture source fill bits");require(!std::memcmp(&wi[j],&si[j],4)&&!std::memcmp(&ws[j],&ss[j],4)&&!std::memcmp(&wj[j],&sj[j],4),"fixture source binary-search full bits");}
        for(int row=0;row<n;++row)for(int j=ptr[row];j<ptr[row+1];++j) {
          int col=ind[j];long double intersection=0,union_value=0,rowsum=0;
          for(int k=0;k<n;++k) {
            bool a=M[size_t(row)*n+k]!=0,b=M[size_t(col)*n+k]!=0;
            long double weight=weighted?(long double)(k+1)/e:1.L;
            if(a)rowsum+=weight;if(a&&b)intersection+=weight;if(a||b)union_value+=weight;
          }
          long double ideal=(long double)float(0.46)*val[j]*(intersection/union_value);
          require(std::fabs((long double)wi[j]-intersection)<=1e-5L,"fixture independent weighted/binary intersection");
          require(std::fabs((long double)work[row]-rowsum)<=1e-5L,"fixture independent volume");
          require(std::isfinite(wj[j])&&std::fabs((long double)wj[j]-ideal)<=1e-5L,"fixture real-edge-scaled mathematical score");
          if(row==col)require(std::fabs(wj[j]-(long double)float(0.46)*val[j])<=1e-5L,"selfpair is gamma times value NOT forced1");
          if(M[size_t(col)*n+row]!=0) {
            int reverse=-1;for(int k=ptr[col];k<ptr[col+1];++k)if(ind[k]==row)reverse=k;
            require(reverse>=0,"reverse directed edge exists");
            require(std::fabs((long double)wj[j]/val[j]-(long double)wj[reverse]/val[reverse])<=1e-5L,"similarity symmetry after undo real-value scale");
          }
        }
      }
    }
  }
  // All scan chunk/tail boundaries, independent analytic sums.
  for(int length:{0,1,15,16,17,31,32,33,255,256,257,511}) {
    int ptr[2]={0,length};std::vector<int>ind(512);std::vector<float>w(512);float work;
    for(int i=0;i<512;++i){ind[i]=i;w[i]=float(i+1)/512;}
    Graph g{1,512,ptr,ind.data(),nullptr};row_stage(g,w.data(),&work,true);
    long double exact=(long double)length*(length+1)/1024;
    require(work==exact,"exact binary-rational16lane chunk/carry/tail volume");
  }
  // Literal final source arithmetic on singular controlled intermediate states.
  int ptr[2]={0,1},ind=0;float value=2,wi=0,ws=0,out;
  Graph singular{1,1,ptr,&ind,&value};final_stage(singular,&wi,&ws,&out);
  require(std::isnan(out),"source zero-union0/0 NaN retained");
  wi=1;ws=1;final_stage(singular,&wi,&ws,&out);require(std::isinf(out),"source singular positive/zero Inf retained");
  wi=2;ws=1;final_stage(singular,&wi,&ws,&out);require(out<0,"no hidden clipping of out-of-domain source intermediate");
  std::printf("FIXTURES checks=%llu failures=%llu\n",checks,failures);return failures?3:0;
}
