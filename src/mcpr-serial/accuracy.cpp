// Validation only: explicit MT recurrence, probability fixtures and independent
// score-order histogram specification. Production always uses source std RNG.
#include "io.h"
#include "kernels.h"
#include "reference.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include <sstream>

static void require(bool ok,const char* message) {
  if(!ok) { fprintf(stderr,"accuracy FAIL: %s\n",message); std::exit(3); }
}
struct IndependentMT {
  uint32_t state[624];
  int index=624;
  IndependentMT() {
    state[0]=19937;
    for(uint32_t i=1;i<624;++i) state[i]=1812433253u*(state[i-1]^(state[i-1]>>30))+i;
  }
  uint32_t next() {
    if(index==624) {
      for(int i=0;i<624;++i) {
        uint32_t y=(state[i]&0x80000000u)|(state[(i+1)%624]&0x7fffffffu);
        state[i]=state[(i+397)%624]^(y>>1)^((y&1u) ? 0x9908b0dfu : 0u);
      }
      index=0;
    }
    uint32_t y=state[index++];
    y^=y>>11; y^=(y<<7)&0x9d2c5680u;
    y^=(y<<15)&0xefc60000u; y^=y>>18;
    return y;
  }
  double uniform() {
    double low=next(),high=next();
    double sum=low+high*4294967296.0;
    double value=sum/18446744073709551616.0;
    return value>=1.0 ? std::nextafter(1.0,0.0) : value;
  }
};
static void rng_check(const std::vector<double>& draws) {
  IndependentMT raw; std::mt19937 source(19937);
  for(int i=0;i<1000000;++i) require(raw.next()==source(),"independent MT19937 recurrence/tempering");
#ifdef __GLIBCXX__
  // Validate this installed libstdc++ polar-normal contract. C++ does not
  // standardize normal_distribution's transformation across different libraries.
  IndependentMT engine;
  size_t at=0;
  while(at<draws.size()) {
    double x,y,q;
    do { x=2.0*engine.uniform()-1.0; y=2.0*engine.uniform()-1.0; q=x*x+y*y; }
    while(q>1.0 || q==0.0);
    double factor=std::sqrt(-2*std::log(q)/q);
    double first=y*factor*1.0+0.0,second=x*factor*1.0+0.0;
    require(draws[at++]==first,"independent normal polar draw");
    if(at<draws.size()) require(draws[at++]==second,"independent saved normal draw");
  }
#endif
}
// Deliberately a two-stage mathematical order specification, not the source
// seeded scan: find maximal non-NaN value, then apply last-class/first tie rank.
static int winner(const double* score,int K) {
  if(std::isnan(score[K-1])) return K-1;
  double maximum=-std::numeric_limits<double>::infinity();
  for(int k=0;k<K;++k)
    if(!std::isnan(score[k])) maximum=std::fmax(maximum,score[k]);
  if(score[K-1]==maximum) return K-1;
  for(int k=0;k<K-1;++k) if(score[k]==maximum) return k;
  require(false,"argmax has eligible candidate"); return -1;
}
static int real_winner(const long double* score,int K) {
  if(std::isnan(score[K-1])) return K-1;
  long double maximum=-std::numeric_limits<long double>::infinity();
  for(int k=0;k<K;++k) if(!std::isnan(score[k]) && score[k]>maximum) maximum=score[k];
  if(score[K-1]==maximum) return K-1;
  for(int k=0;k<K-1;++k) if(score[k]==maximum) return k;
  require(false,"real argmax eligibility"); return -1;
}
static unsigned long long math_draws=0,real_winner_differences=0;
static std::vector<double> histogram(const std::vector<double>& a,const std::vector<double>& r,
                                     int n,int K,int M,bool real_assessment) {
  std::vector<double> counts((size_t)n*K,0);
  for(int row=0;row<n;++row)
    for(int draw=0;draw<M;++draw) {
      double scores[21];
      long double real_scores[21];
      for(int k=0;k<K;++k) {
        volatile double rounded=a[(size_t)row*K+k]+r[(size_t)draw*K+k];
        scores[k]=rounded;
        if(real_assessment) real_scores[k]=(long double)a[(size_t)row*K+k]+r[(size_t)draw*K+k];
      }
      int chosen=winner(scores,K);
      counts[(size_t)row*K+chosen]+=1;
      if(real_assessment && chosen!=real_winner(real_scores,K)) ++real_winner_differences;
      ++math_draws;
    }
  return counts;
}
static void exact(const std::vector<double>& a,const std::vector<double>& b,const char* message) {
  require(a.size()==b.size() && std::memcmp(a.data(),b.data(),a.size()*sizeof(double))==0,message);
}
static void check_probs(const std::vector<double>& probs,const std::vector<double>& counts,
                        const std::vector<double>& expected,int n,int K,int M,bool transposed) {
  require(probs.size()==(size_t)n*K && counts.size()==probs.size(),"output shape");
  for(int row=0;row<n;++row) {
    int sum=0;
    for(int k=0;k<K;++k) {
      size_t from=transposed ? (size_t)k*n+row : (size_t)row*K+k;
      double c=counts[from],p=probs[from];
      require(c==expected[(size_t)row*K+k] && c>=0 && c<=M && c==std::floor(c),"actual raw integer histogram");
      require(std::isfinite(p) && p>=0 && p<=1 && p==c/(double)M,"exact count normalization/bounds");
      sum+=(int)c;
    }
    require(sum==M,"all draw votes conserved per row");
  }
}
static std::vector<double> run_fixture(const std::vector<double>& a,const std::vector<double>& r,
                                       int n,int K,int M) {
  auto expected=histogram(a,r,n,K,M,false);
  auto ta=transpose(a,K,n),tr=transpose(r,K,M);
  std::vector<double> probs((size_t)n*K,-999),counts(probs.size(),-999),ref(probs.size()),refcounts(probs.size());
  reference(a.data(),r.data(),ref.data(),n,K,M,refcounts.data());
  check_probs(ref,refcounts,expected,n,K,M,false);
  for(int stage=1;stage<=3;++stage)
    for(int rep=0;rep<2;++rep) {
      int threads=stage==3 ? 96 : 192,blocks=(n+threads-1)/threads;
      if(stage==1) compute_probs(a.data(),r.data(),probs.data(),n,K,M,threads,blocks,counts.data());
      else if(stage==2) compute_probs_unitStrides(ta.data(),tr.data(),probs.data(),n,K,M,threads,blocks,counts.data());
      else compute_probs_unitStrides_sharedMem(ta.data(),tr.data(),probs.data(),n,K,M,threads,blocks,counts.data());
      check_probs(probs,counts,expected,n,K,M,stage!=1);
    }
  reference_unitStrides(ta.data(),tr.data(),ref.data(),n,K,M,refcounts.data());
  check_probs(ref,refcounts,expected,n,K,M,true);
  return expected;
}
static void fixtures() {
  int cases=0;
  auto check=[&](const std::vector<double>& a,const std::vector<double>& r,int K,int M,
                  const std::vector<double>& expected) {
    auto c=run_fixture(a,r,1,K,M);
    exact(c,expected,"known controlled count"); ++cases;
  };
  check({0},{0,2,-3},1,3,{3});
  check({0,0,0},{0,0,0,0,0,0},3,2,{0,0,2}); // last wins all-zero ties
  check({2,2,0},{0,0,0},3,1,{1,0,0}); // first nonlast tied maximum
  check({2,0,2},{0,0,0},3,1,{0,0,1}); // last tied maximum
  check({0,0,0},{2,0,0,0,2,0,0,0,2},3,3,{1,1,1}); // exchangeability
  check({100,100,100},{2,0,0,0,2,0,0,0,2},3,3,{1,1,1}); // common shift
  check({0,0,0},{4,0,0,0,4,0,0,0,4},3,3,{1,1,1}); // positive scale
  check({1000,-1000,0},{-2,0,2,2,0,-2},3,2,{2,0,0}); // deterministic support/zero probabilities
  double inf=std::numeric_limits<double>::infinity(),nan=std::numeric_limits<double>::quiet_NaN();
  check({inf,0,-inf},{0,0,0},3,1,{1,0,0});
  check({inf,0,inf},{0,0,0},3,1,{0,0,1});
  check({-inf,-inf,-inf},{0,0,0},3,1,{0,0,1});
  check({0,0,nan},{0,0,0},3,1,{0,0,1}); // source comparison semantics, not a valid probability model
  check({nan,2,0},{0,0,0},3,1,{0,1,0});
  // Every integer score triple on {-1,0,1}: exhaustive ordering/tie cases.
  for(int a=-1;a<=1;++a) for(int b=-1;b<=1;++b) for(int c=-1;c<=1;++c) {
    std::vector<double> alpha={(double)a,(double)b,(double)c};
    int high=std::max(a,std::max(b,c));
    int chosen=c==high ? 2 : a==high ? 0 : 1;
    std::vector<double> e(3,0); e[chosen]=1;
    check(alpha,{0,0,0},3,1,e);
  }
  for(int n: {1,95,96,97,191,192,193}) {
    int K=21,M=17;
    std::vector<double> a((size_t)n*K),r((size_t)M*K);
    for(size_t i=0;i<a.size();++i) a[i]=double(int(i%29)-14)/8;
    for(size_t i=0;i<r.size();++i) r[i]=double(int(i%19)-9)/4;
    run_fixture(a,r,n,K,M); ++cases;
  }
  // Validation-only known Gaussian difference law; no production replacement.
  auto r=normal_draws(10000,2); rng_check(r);
  for(double difference: {-2.0,0.0,2.0}) {
    auto c=run_fixture({difference,0},r,1,2,10000);
    double probability=0.5*std::erfc(-difference/2);
    double empirical=c[0]/10000;
    // Hoeffding bound: P(|p_hat-p|>=epsilon)<=2 exp(-2 M epsilon^2).
    // Choose total tail budget 1e-9 per controlled fixture, independent of native tolerance.
    double epsilon=std::sqrt(std::log(2e9)/(2*10000));
    require(std::fabs(empirical-probability)<epsilon,"known two-class Gaussian probability statistical bound");
    printf("known probability delta=%g empirical=%.6f analytic=%.6f Hoeffding=%.6f\n",
      difference,empirical,probability,epsilon);
    ++cases;
  }
  printf("fixtures PASS: %d controlled/exhaustive/tail/probability cases, all3 variants x2 calls\n",cases);
}
static std::vector<double> independent_csv(const char* path,int n,int K) {
  FILE* file=fopen(path,"r"); require(file!=nullptr,"independent input open");
  std::vector<double> values((size_t)n*K);
  for(size_t i=0;i<values.size();++i) {
    require(fscanf(file,"%lf",&values[i])==1 && std::isfinite(values[i]),"independent CSV value");
    int delimiter=fgetc(file);
    require(delimiter==(i%(size_t)K==(size_t)K-1 ? '\n' : ','),"independent CSV delimiter/shape");
  }
  require(fgetc(file)==EOF,"independent CSV full size"); fclose(file); return values;
}
static std::vector<double> read_array(FILE* file,size_t n) {
  std::vector<double> a(n);
  require(fread(a.data(),sizeof(double),n,file)==n,"complete capture array");
  return a;
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==1) return 0;
  if(argc==3 && std::strcmp(argv[1],"--inputs")==0) {
    std::vector<double> a;
    require(load_csv(argv[2],26280,21,a),"production CSV loader");
    exact(a,independent_csv(argv[2],26280,21),"all551880 independently parsed inputs");
    rng_check(normal_draws(10000,21));
    printf("inputs/RNG PASS: all551880 CSV values and210000 normal draws\n");
    return 0;
  }
  require(argc==3,"accuracy input.csv capture.bin");
  const int n=26280,K=21,M=10000;
  FILE* file=fopen(argv[2],"rb"); require(file!=nullptr,"capture open");
  int header[5];
  require(fread(header,sizeof(int),5,file)==5 && header[0]==0x4d435052 &&
    header[1]==n && header[2]==K && header[3]==M && header[4]>0,"capture header/source shape");
  int repeats=header[4];
  auto alpha=read_array(file,(size_t)n*K),rands=read_array(file,(size_t)M*K);
  exact(alpha,independent_csv(argv[1],n,K),"all actual alpha inputs independently parsed");
  exact(rands,normal_draws(M,K),"all actual std seed19937 normal draws");
  rng_check(rands);
  std::vector<double> source((size_t)n*K),source_counts(source.size());
  reference(alpha.data(),rands.data(),source.data(),n,K,M,source_counts.data());
  auto captured_ref=read_array(file,source.size()),captured_refcounts=read_array(file,source.size());
  exact(captured_ref,source,"native CPU row-major full reference");
  exact(captured_refcounts,source_counts,"native CPU row-major raw counts");
  auto expected=histogram(alpha,rands,n,K,M,true);
  check_probs(source,source_counts,expected,n,K,M,false);
  printf("full source-row/reference/independent histogram PASS\n"); fflush(stdout);
  unsigned long long output_values=0,count_values=0,rows=0,records=0;
  for(int stage=1;stage<=3;++stage) {
    if(stage==2) {
      auto ta=read_array(file,alpha.size()),tr=read_array(file,rands.size());
      for(int i=0;i<n;++i) for(int k=0;k<K;++k)
        require(ta[(size_t)k*n+i]==alpha[(size_t)i*K+k],"all actual transposed alpha entries");
      for(int m=0;m<M;++m) for(int k=0;k<K;++k)
        require(tr[(size_t)k*M+m]==rands[(size_t)m*K+k],"all actual transposed draw entries");
      reference_unitStrides(ta.data(),tr.data(),source.data(),n,K,M,source_counts.data());
      captured_ref=read_array(file,source.size()); captured_refcounts=read_array(file,source.size());
      exact(captured_ref,source,"native CPU unit-stride full reference");
      exact(captured_refcounts,source_counts,"native CPU unit-stride raw counts");
      check_probs(source,source_counts,expected,n,K,M,true);
    }
    for(int rep=0;rep<repeats;++rep) {
      int tag[2];
      require(fread(tag,sizeof(int),2,file)==2 && tag[0]==stage && tag[1]==rep,"physical output call stage/repeat");
      auto probs=read_array(file,source.size()),counts=read_array(file,source.size());
      exact(probs,source,"every actual physical-call probability vs source CPU");
      exact(counts,source_counts,"every actual physical-call raw count vs source CPU");
      check_probs(probs,counts,expected,n,K,M,stage!=1);
      output_values+=probs.size(); count_values+=counts.size(); rows+=n; ++records;
      printf("stage%d repeat%d full source/count/probability/math PASS\n",stage,rep); fflush(stdout);
    }
  }
  require(fgetc(file)==EOF,"capture no trailing bytes"); fclose(file);
  printf("PASS: %llu physical variant calls, %llu actual probabilities, %llu actual raw counts, %llu rows; full551880 inputs/210000 draws/transposes/source references exact\n",
    records,output_values,count_values,rows);
  printf("independent math: %llu draw classifications including fixtures; %llu FP64-vs-long-double winner differences; no tolerance changes\n",
    math_draws,real_winner_differences);
}
