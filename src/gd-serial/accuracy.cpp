// Source oracle: unchanged original compute_ref/L2_norm_ref/update_ref.
// Mathematical oracle: long-double logistic objective/gradient, not expf/logf
// production reuse. Checks every captured field and every normalized input.
#define main gd_benchmark_main
#include "main.cpp"
#undef main
#include <cstdint>
#include <cstring>
#include <stdexcept>

static uint64_t checks = 0;
static long double max_score = 0, max_grad = 0, max_objective = 0;
static void require(bool ok, const char *what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}
static void same(const void *a, const void *b, size_t bytes, const char *what) {
  require(memcmp(a, b, bytes) == 0, what);
}
static void read_actual(FILE *f, void *p, size_t bytes) {
  require(fread(p, 1, bytes, f) == bytes, "truncated capture");
}
static long double softplus(long double z) {
  return std::max(z, 0.L) + log1pl(expl(-fabsl(z)));
}
static long double sigmoid(long double z) {
  if (z >= 0) return 1.L/(1.L+expl(-z));
  long double e = expl(z); return e/(1.L+e);
}
static long double objective(const Classification_Data_CRS &A,
                             const std::vector<long double> &x,
                             long double lambda,
                             std::vector<long double> *gradient = nullptr) {
  long double result = 0;
  if (gradient) gradient->assign(A.n, 0);
  for (int r = 0; r < A.m; ++r) {
    long double dot = 0;
    for (int j = A.row_ptr[r]; j < A.row_ptr[r+1]; ++j)
      dot += (long double)A.values[j]*x[A.col_index[j]];
    result += softplus(-A.y_label[r]*dot)/A.m;
    if (gradient) for (int j = A.row_ptr[r]; j < A.row_ptr[r+1]; ++j)
      (*gradient)[A.col_index[j]] -=
        A.y_label[r]*(long double)A.values[j]*sigmoid(-A.y_label[r]*dot)/A.m;
  }
  for (int i = 0; i < A.n; ++i) {
    result += lambda*x[i]*x[i]/2;
    if (gradient) (*gradient)[i] += lambda*x[i];
  }
  return result;
}

static void fixtures() {
  // Two orthogonal normalized observations. The unique regularized minimum
  // is (z,-z), where lambda*z = 1/(2*(1+exp(z))).
  Classification_Data_CRS A;
  A.m=2; A.n=2; A.nzmax=2; A.row_ptr={0,1,2};
  A.col_index={0,1}; A.values={1,1}; A.y_label={1,-1};
  const long double lambda=0.125L;
  long double lo=0, hi=4;
  for(int i=0;i<100;++i) {
    long double mid=(lo+hi)/2;
    if(lambda*mid < sigmoid(-mid)/2) lo=mid; else hi=mid;
  }
  std::vector<long double> optimum={(lo+hi)/2,-(lo+hi)/2}, gradient;
  long double best=objective(A,optimum,lambda,&gradient);
  for(auto g:gradient) require(fabsl(g)<1e-17L,"known convex stationary point");
  for(int a=-8;a<=8;++a) for(int b=-8;b<=8;++b) {
    std::vector<long double> x={a/4.L,b/4.L};
    long double value=objective(A,x,lambda,&gradient);
    require(value+1e-17L>=best,"convex global minimum grid");
    for(int c=0;c<2;++c) {
      auto plus=x, minus=x; const long double h=1e-5L;
      plus[c]+=h; minus[c]-=h;
      long double fd=(objective(A,plus,lambda)-objective(A,minus,lambda))/(2*h);
      require(fabsl(fd-gradient[c])<1e-10L,"finite-difference gradient");
    }
    auto next=x;
    for(int c=0;c<2;++c) next[c]-=gradient[c];
    require(objective(A,next,lambda)<=value+1e-17L,"bounded-step descent");
    std::vector<float> sx={(float)x[0],(float)x[1]}, sg(2);
    float total=0; int correct=0; float rows[8];
    compute_serial(sx,sg,A,total,correct,rows);
    for(int c=0;c<2;++c)
      require(fabsl(sg[c]/2.L+lambda*sx[c]-gradient[c])<1e-7L,
              "actual source gradient against analytic fixture");
  }
  // Conflicting labels, same feature: zero is the exact symmetric optimum;
  // prediction 0.5 uses the source >= tie rule, hence one correct label.
  A.n=1; A.col_index={0,0};
  std::vector<float> sx(1,0), sg(1,0); float total=0; int correct=0;
  compute_serial(sx,sg,A,total,correct);
  require(sg[0]==0 && correct==1,"symmetric optimum and classification tie");
  require(fabsl(total/2.L-logl(2.L))<3e-8L,"zero-logit known loss");
  // Sparse empty row is legal; a present all-zero row is source-undefined
  // normalization (0/0), deliberately not repaired by the production parser.
  A.row_ptr={0,0,1}; A.col_index={0}; A.values={1}; A.nzmax=1;
  sx[0]=0;sg[0]=0;total=0;correct=0;
  compute_serial(sx,sg,A,total,correct);
  require(sg[0]==0.5f && correct==1,"empty sparse row and boundary feature");
  require(sigmoid(1000)==1 && sigmoid(-1000)>=0 && sigmoid(-1000)<1e-400L,
          "independent logistic limits");
  printf("fixtures PASS checks=%llu\n",(unsigned long long)checks);
}

static void independent_input(const char *path, const Classification_Data_CRS &A) {
  std::ifstream f(path); require(bool(f),"raw input open");
  std::string line; int row=0; size_t pos=0;
  while(std::getline(f,line)) {
    const char *p=line.c_str(); char *end;
    long label=strtol(p,&end,10);
    if(end==p) continue;
    require(row<A.m && label==A.y_label[row],"raw label"); p=end;
    std::vector<long double> raw;
    while(true) {
      while(*p==' ' || *p=='\t' || *p=='\r') ++p;
      if(!*p) break;
      long col=strtol(p,&end,10); require(end!=p && *end==':',"raw column syntax");
      p=end+1; long double value=strtold(p,&end);
      require(end!=p && pos+raw.size()<A.values.size(),"raw value syntax");
      require(col-1==A.col_index[pos+raw.size()],"raw column/order");
      // Original stof rounds input to FP32 before double normalization.
      raw.push_back((float)value); p=end;
    }
    require(pos==(size_t)A.row_ptr[row] && pos+raw.size()==(size_t)A.row_ptr[row+1],
            "raw sparse row boundaries");
    long double norm=0; for(auto v:raw) norm+=v*v; norm=sqrtl(norm);
    long double norm2=0;
    for(auto v:raw) {
      long double expected=v/norm, got=A.values[pos++]; norm2+=got*got;
      require(fabsl(got-expected)<=2*std::numeric_limits<float>::epsilon()*fabsl(expected),
              "independent normalized input");
    }
    require(raw.empty() || fabsl(norm2-1)<3e-7L,"unit observation norm");
    ++row;
  }
  require(row==A.m && pos==A.values.size(),"complete raw input");
}

static void validate(const char *input, const char *capture) {
  Classification_Data_CRS A; get_CRSM_from_svm(A,input);
  independent_input(input,A);
  FILE *f=fopen(capture,"rb"); require(f!=nullptr,"capture open");
  int h[5]; read_actual(f,h,sizeof(h));
  require(h[0]==0x47443131 && h[1]==A.m && h[2]==A.n && h[3]==A.nzmax &&
          h[4]>0,"capture shape");
  float lambda,alpha;read_actual(f,&lambda,4);read_actual(f,&alpha,4);
  std::vector<int> ints(A.row_ptr.size());
  read_actual(f,ints.data(),ints.size()*4);
  same(ints.data(),A.row_ptr.data(),ints.size()*4,"all source row pointers");
  ints.resize(A.col_index.size());read_actual(f,ints.data(),ints.size()*4);
  same(ints.data(),A.col_index.data(),ints.size()*4,"all source column indices");
  std::vector<float> values(A.values.size());read_actual(f,values.data(),values.size()*4);
  same(values.data(),A.values.data(),values.size()*4,"all source normalized values");
  ints.resize(A.m);read_actual(f,ints.data(),ints.size()*4);
  same(ints.data(),A.y_label.data(),ints.size()*4,"all source labels");
  values.clear();values.shrink_to_fit();ints.clear();ints.shrink_to_fit();
  std::vector<float> x(A.n,0),before(A.n),after(A.n),grad(A.n),sg(A.n),rows(4*A.m);
  std::vector<long double> widegrad(A.n),sumabs(A.n),gradbound(A.n);
  const long double eps=std::numeric_limits<float>::epsilon()/2.L;
  long double previous=std::numeric_limits<long double>::infinity();
  int increases=0;
  for(int k=0;k<h[4];++k) {
    read_actual(f,before.data(),before.size()*4);
    same(before.data(),x.data(),x.size()*4,"all source pre-update state");
    read_actual(f,rows.data(),rows.size()*4);read_actual(f,grad.data(),grad.size()*4);
    float total,norm;int correct;
    read_actual(f,&total,4);read_actual(f,&norm,4);read_actual(f,&correct,4);
    read_actual(f,after.data(),after.size()*4);
    std::fill(sg.begin(),sg.end(),0);float st=0,sn=0;int sc=0;
    compute_ref(x.data(),sg.data(),A.row_ptr.data(),A.col_index.data(),
                A.values.data(),A.y_label.data(),st,sc,A.m);
    L2_norm_ref(x.data(),sn,A.n);
    same(grad.data(),sg.data(),grad.size()*4,"all original source gradient bits");
    same(&total,&st,4,"source objective sum bits");same(&norm,&sn,4,"source L2 bits");
    require(correct==sc,"source classification count");
    std::fill(widegrad.begin(),widegrad.end(),0);
    std::fill(sumabs.begin(),sumabs.end(),0);
    std::fill(gradbound.begin(),gradbound.end(),0);
    long double loss=0,lossbound=0;int wc=0;
    for(int r=0;r<A.m;++r) {
      long double dot=0,absolute=0;float source_dot=0;
      for(int j=A.row_ptr[r];j<A.row_ptr[r+1];++j) {
        float av=A.values[j], xv=x[A.col_index[j]];
        source_dot+=av*xv;
        long double product=(long double)av*xv;
        dot+=product;absolute+=fabsl(product);
      }
      float sv=logf(1.f+expf(-source_dot*A.y_label[r]));
      float sp=1.f/(1.f+expf(-source_dot));
      float sa=expf(-A.y_label[r]*source_dot);sa=sa/(1.f+sa);
      const float source_rows[]={source_dot,sv,sp,sa};
      same(rows.data()+4*r,source_rows,sizeof(source_rows),"all source row fields");
      long double v=softplus(-A.y_label[r]*dot),p=sigmoid(dot),a=sigmoid(-A.y_label[r]*dot);
      int ops=2*(A.row_ptr[r+1]-A.row_ptr[r])+2;
      long double dotbound=ops*eps/(1-ops*eps)*absolute;
      long double de=fabsl(rows[4*r]-dot);max_score=std::max(max_score,de);
      require(de<=dotbound+1e-30L,"independent sparse dot forward error");
      require(fabsl(rows[4*r+1]-v)<=dotbound+8*eps*(1+v),"independent row loss");
      require(fabsl(rows[4*r+2]-p)<=dotbound/4+8*eps,"independent prediction");
      require(fabsl(rows[4*r+3]-a)<=dotbound/4+8*eps,"independent gradient rate");
      // Exact mathematical decision is stable outside the forward-error band.
      if(fabsl(dot)>dotbound+8*eps)
        require((rows[4*r+2]>=0.5f)==(dot>=0),"independent classification sign");
      if(rows[4*r+2]>=0.5f ? A.y_label[r]==1 : A.y_label[r]==-1) ++wc;
      loss+=v;lossbound+=dotbound+8*eps*(1+v);
      for(int j=A.row_ptr[r];j<A.row_ptr[r+1];++j) {
        int c=A.col_index[j];long double av=A.values[j];
        long double term=-A.y_label[r]*av*a;
        widegrad[c]+=term;sumabs[c]+=fabsl(term);
        gradbound[c]+=fabsl(av)*(dotbound/4+12*eps);
      }
    }
    require(wc==correct,"independent all-row classification conservation");
    long double wn=0;
    for(int c=0;c<A.n;++c) {
      long double bound=gradbound[c]+(A.m*eps/(1-A.m*eps))*sumabs[c];
      long double de=fabsl(grad[c]-widegrad[c]);max_grad=std::max(max_grad,de);
      require(de<=bound+1e-30L,"independent full gradient forward error");
      long double old=x[c];wn+=old*old;
      long double ideal=old-(long double)alpha*(widegrad[c]/A.m+(long double)lambda*old);
      long double ub=fabsl(alpha)*bound/A.m+
        8*eps*(fabsl(old)+fabsl(alpha)*(fabsl(grad[c])/A.m+fabsl(lambda*old)));
      require(fabsl(after[c]-ideal)<=ub+1e-30L,"independent every coordinate update");
    }
    long double actual_obj=total/(float)A.m+0.5f*lambda*norm;
    long double ideal_obj=loss/A.m+0.5L*lambda*wn;
    long double ob=(lossbound+A.m*eps/(1-A.m*eps)*fabsl(loss))/A.m+
      fabsl(lambda)*0.5L*(A.n*eps/(1-A.n*eps))*wn+8*eps*(1+fabsl(ideal_obj));
    long double oe=fabsl(actual_obj-ideal_obj);max_objective=std::max(max_objective,oe);
    require(oe<=ob,"independent full regularized objective");
    if(ideal_obj>previous+ob) ++increases;
    previous=ideal_obj;
    update_ref(x.data(),sg.data(),A.m,A.n,lambda,alpha);
    same(x.data(),after.data(),after.size()*4,"all original source updated states");
    printf("iteration=%d source_bits=exact rows=%d coordinates=%d objective=%.12Lg math=PASS\n",
           k,A.m,A.n,ideal_obj);
  }
  require(fgetc(f)==EOF && !ferror(f),"complete capture EOF");fclose(f);
  printf("full PASS iterations=%d rows=%d features=%d nnz=%ld checks=%llu "
         "max_dot_error=%.9Lg max_gradient_error=%.9Lg max_objective_error=%.9Lg "
         "objective_increases=%d (descent is not promised for arbitrary alpha)\n",
         h[4],A.m,A.n,A.nzmax,(unsigned long long)checks,max_score,max_grad,max_objective,increases);
}
int main(int argc,char **argv) {
  try {
    if(argc==2 && std::string(argv[1])=="--fixtures") {fixtures();return 0;}
    if(argc==4 && std::string(argv[1])=="--validate") {validate(argv[2],argv[3]);return 0;}
    fprintf(stderr,"Usage: accuracy --fixtures | --validate INPUT CAPTURE\n");return 1;
  } catch(const std::exception &e) {fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",
      e.what(),(unsigned long long)checks);return 3;}
}
