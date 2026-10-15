// Test-only literal source control plus independent antiderivative and dyadic math.
#include "kernel.h"
#include <math.h>
#include "reference.h"
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
#include <exception>
#include <stdexcept>

static unsigned long long checks=0,failures=0;
static long double maximum=0;
static long double maximum_segment_continuum=0;
static void check(bool yes,const char*label){++checks;if(!yes){if(failures<12)std::fprintf(stderr,"FAIL %s\n",label);++failures;}}
static bool bits(double a,double b){return std::memcmp(&a,&b,8)==0;}
static double source_f(double x){return exp(x)*sin(x);}
static unsigned source_bit(int n){return log2((float)(n&-n))+1;}
static double source_team(double a,double b,int blockIdx_x,int gridDim_x,int blockDim_x){
  double smem[17*64];
  double lane0[17]={};
  double saved_a=a,saved_b=b;
  for(int threadIdx_x=0;threadIdx_x<blockDim_x;++threadIdx_x){
    a=saved_a;b=saved_b;
    double diff=(b-a)/gridDim_x,step;
    int k;
    int max_eval=(1<<(17-1));
    b=a+(blockIdx_x+1)*diff;
    a+=blockIdx_x*diff;
    step=(b-a)/max_eval;
    double local_col[17];
    for(int i=0;i<17;i++)local_col[i]=0.0;
    if(!threadIdx_x){k=blockDim_x;local_col[0]=source_f(a)+source_f(b);}else k=threadIdx_x;
    for(;k<max_eval;k+=blockDim_x)local_col[17-source_bit(k)]+=2.0*source_f(a+step*k);
    for(int i=0;i<17;i++)smem[17*threadIdx_x+i]=local_col[i];
    if(!threadIdx_x)for(int i=0;i<17;++i)lane0[i]=local_col[i];
  }
  for(int threadIdx_x=0;threadIdx_x<17;++threadIdx_x){
    double sum=0.0;
    for(int i=threadIdx_x;i<blockDim_x*17;i+=17)sum+=smem[i];
    smem[threadIdx_x]=sum;
  }
  double*table=lane0;
  table[0]=smem[0];
  for(int k=1;k<17;k++)table[k]=table[k-1]+smem[k];
  for(int k=0;k<17;k++)table[k]*=(b-a)/(1<<(k+1));
  for(int col=0;col<17-1;col++)
    for(int row=17-1;row>col;row--)
      table[row]=table[row]+(table[row]-table[row-1])/((int64_t(1)<<(2*col+1))-1);
  return table[17-1];
}
static long double primitive(long double x){return expl(x)*(sinl(x)-cosl(x))/2;}
// Independent closed-form dyadic trapezoids for exp((1+i)x), followed by
// the algebraic polynomial of the source's unusual extrapolation factors.
// No source point traversal, lane sums, first-bit grouping or row updates.
static long double analytic_discrete(long double a,long double b){
  if(a==b)return 0;
  long double d=b-a,e=expl(d),s=sinl(d/2);
  long double dr=expm1l(d)-2*e*s*s,di=e*sinl(d);
  long double delta_re=expl(a)*(dr*cosl(a)-di*sinl(a));
  long double delta_im=expl(a)*(dr*sinl(a)+di*cosl(a));
  long double polynomial[17]={1};int degree=0;
  for(int col=0;col<16;++col){
    long double q=ldexpl(1.0L,2*col+1),next[17]={};
    for(int j=0;j<=degree;++j){next[j]+=polynomial[j]*q/(q-1);next[j+1]-=polynomial[j]/(q-1);}
    ++degree;for(int j=0;j<=degree;++j)polynomial[j]=next[j];
  }
  long double value=0;
  for(int j=0;j<17;++j){
    long double h=ldexpl(d,j-16),t=sinl(h/2),den=expm1l(h)*expm1l(h)+4*expl(h)*t*t;
    long double re=expm1l(2*h)/den,im=-2*expl(h)*sinl(h)/den;
    value+=polynomial[j]*(h/2)*(delta_re*im+delta_im*re);
  }
  return value;
}
static void actual_math(double value,long double a,long double b){
  long double exact=primitive(b)-primitive(a),error=fabsl((long double)value-exact);
  if(error>maximum)maximum=error;
  check(std::isfinite(value)&&error<=1e-7L,"independent analytic antiderivative abs1e-7");
}
static void fixtures(){
  // Every legal lane count and non-power-of-two group partition.
  for(int wgs=17;wgs<=64;++wgs)for(int groups:{1,2,3,5}){
    std::vector<double>out(groups+2,12345);
    romberg(-1,2,out.data()+1,groups,wgs);
    check(out.front()==12345&&out.back()==12345,"output canaries");
    double diff=3.0/groups,sum=0;
    for(int g=0;g<groups;++g){
      double a=-1+g*diff,b=-1+(g+1)*diff;
      check(bits(out[g+1],source_team(-1,2,g,groups,wgs)),"literal source all lane/row arithmetic exact");
      actual_math(out[g+1],a,b);sum+=out[g+1];
    }
    actual_math(sum,-1,2);
    std::vector<double>again(groups);romberg(-1,2,again.data(),groups,wgs);
    for(int g=0;g<groups;++g)check(bits(again[g],out[g+1]),"physical repeat reset");
  }
  for(double endpoint:{-2.0,0.0,0.5,2.0,15.0}){
    double value;romberg(endpoint,endpoint,&value,1,64);check(value==0,"zero length");
    double reverse;romberg(endpoint,0,&reverse,1,64);
    check(bits(reverse,source_team(endpoint,0,0,1,64)),"reverse interval literal source exact");
    if(endpoint==15){
      long double error=fabsl((long double)reverse-(primitive(0)-primitive(endpoint)));
      check(error>1e-7L,"expected original single-wide-interval nonconvergence");
      std::printf("SOURCE_LIMIT reverse15-to0 onegroup analytic_abs=%.12Lg exceeds unchanged EPS; not an accuracy PASS\n",error);
    }else actual_math(reverse,endpoint,0);
  }
  // Independent trailing-zero partition proves every source point is visited once.
  for(int lanes=17;lanes<=64;++lanes){
    std::vector<unsigned char>visits(65536,0);
    unsigned long long bins[17]={};
    for(int lane=0;lane<lanes;++lane)for(int k=lane?lane:lanes;k<65536;k+=lanes){
      ++visits[k];int v=k,z=0;while((v%2)==0){v/=2;++z;}
      unsigned row=16-z;check(source_bit(k)==unsigned(z+1),"source log2 vs integer two-adic valuation");++bins[row];
    }
    for(int k=1;k<65536;++k)check(visits[k]==1,"complete disjoint 65535 interior samples");
    check(visits[0]==0,"endpoints separate");
    for(int row=1;row<17;++row)check(bins[row]==(1ULL<<(row-1)),"dyadic row population");
  }
  check(((int64_t(1)<<31)-1)==2147483647,"defined final source denominator");
  check(fabsl(primitive(0)+0.5L)<1e-18L,"known exact primitive at zero");
}
static void read_exact(FILE*f,void*p,size_t n){if(std::fread(p,1,n,f)!=n)throw std::runtime_error("truncated capture");}
static void full(const char*path){
  FILE*f=std::fopen(path,"rb");if(!f)throw std::runtime_error("capture open");
  try{
    long long header[5];read_exact(f,header,sizeof(header));
    if(header[0]!=0x524f4d31||header[1]!=1||header[2]<=0||header[2]>1000000||header[3]<17||header[3]>64||header[4]<=0||header[4]>100000)throw std::runtime_error("invalid capture header");
    int nwg=header[2],wgs=header[3],repeat=header[4];
    std::vector<double>expected(nwg),actual(nwg);
    double diff=15.0/nwg;
    for(int g=0;g<nwg;++g)expected[g]=source_team(0,15,g,nwg,wgs);
    double source_sum=0;for(double value:expected)source_sum+=value;
    check(fabs(source_sum-reference(source_f,0,15,17,1e-7))<=1e-7,"original full-interval CPU native verification");
    for(int r=0;r<repeat;++r){
      read_exact(f,actual.data(),nwg*sizeof(double));double observed;read_exact(f,&observed,8);
      double total=0;
      for(int g=0;g<nwg;++g){
        check(bits(actual[g],expected[g]),"EVERY actual group EVERY physical repeat source exact");
        long double a=g*diff,b=(g+1)*diff;
        long double discrete=analytic_discrete(a,b);
        check(std::isfinite(actual[g])&&fabsl((long double)actual[g]-discrete)<=1e-7L,"EVERY actual segment independent analytic fixed-grid operator abs1e-7");
        long double continuous_error=fabsl((long double)actual[g]-(primitive(b)-primitive(a)));
        if(continuous_error>maximum_segment_continuum)maximum_segment_continuum=continuous_error;
        total+=actual[g];
      }
      check(bits(observed,total)&&bits(observed,source_sum),"EVERY actual native left sum");
      actual_math(observed,0,15);
    }
    if(std::fgetc(f)!=EOF||std::ferror(f))throw std::runtime_error("trailing/corrupt capture");
    if(std::fclose(f)!=0){f=nullptr;throw std::runtime_error("capture close");}f=nullptr;
    std::printf("ALL actual groups/repeats %d %d %d source/fixed-grid math and global continuous integral checked; diagnostic max_segment_continuum_abs=%.12Lg (sourceEPS applies to global sum)\n",nwg,wgs,repeat,maximum_segment_continuum);
  }catch(...){if(f)std::fclose(f);throw;}
}
int main(int argc,char**argv)try{
  if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
  else if(argc==3&&!std::strcmp(argv[1],"--state"))full(argv[2]);
  else return 2;
  std::printf("checks=%llu failures=%llu max_analytic_abs=%.12Lg %s\n",checks,failures,maximum,failures?"FAIL":"PASS");
  return failures?1:0;
}catch(const std::exception&e){std::fprintf(stderr,"capture/check error: %s\n",e.what());return 2;}
