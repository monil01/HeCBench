// Source FP32 reference plus independent reversed wide-integer correlation.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <cfloat>
#include <cfenv>
#include <stdexcept>
#include <limits>

static uint64_t checks=0,actual_fields=0,math_fields=0,rng_draws=0;
static void require(bool ok,const char *what) {++checks;if(!ok)throw std::runtime_error(what);}
static bool same(float a,float b) {return !std::memcmp(&a,&b,4);}

// Independent glibc rand context: Park-Miller seed followed by lag31/3
// additive uint32 recurrence,310 startup steps, high31 result bits. Production
// continues to use its original srand/rand, not this model.
struct MathRand {
  uint32_t state[31];int front=3,rear=0;
  explicit MathRand(uint32_t seed) {
    state[0]=seed;
    for(int i=1;i<31;++i)state[i]=uint32_t(uint64_t(state[i-1])*16807%2147483647);
    for(int i=0;i<310;++i)next();
  }
  uint32_t next() {
    uint32_t word=state[front]+state[rear];state[front]=word;
    if(++front==31)front=0;
    if(++rear==31)rear=0;
    return word>>1;
  }
};
struct Shape {int N,C,M,Win,Hin,K;};
static size_t input_size(const Shape &s) {return size_t(s.N)*s.C*s.Hin*s.Win;}
static size_t weight_size(const Shape &s) {return size_t(s.M)*s.C*s.K*s.K;}
static size_t output_size(const Shape &s) {return size_t(s.N)*s.M*(s.Hin-s.K+1)*(s.Win-s.K+1);}
static uint64_t bound(const Shape &s) {return uint64_t(s.C)*s.K*s.K*12*30;}
static uint64_t forecast(const Shape &s,int repeat) {
  return 32+2*(112+8*(input_size(s)+weight_size(s)+output_size(s))+24)+32*(1000ULL+repeat);
}

// Flat output decode and reversed channel/row/column integer summation; no
// production macros/function, no FP32 accumulation or cached dot products.
static int64_t integer_dot(const Shape &s,const float *x,const float *weights,size_t flat) {
  size_t out_width=size_t(s.Win+1-s.K),out_height=size_t(s.Hin+1-s.K);
  size_t col=flat%out_width;flat/=out_width;
  size_t row=flat%out_height;flat/=out_height;
  size_t feature=flat%size_t(s.M),batch=flat/size_t(s.M);
  int64_t sum=0;
  for(int channel=s.C-1;channel>=0;--channel)
    for(int dy=s.K-1;dy>=0;--dy)
      for(int dx=s.K-1;dx>=0;--dx) {
        size_t xi=((batch*s.C+size_t(channel))*s.Hin+row+size_t(dy))*s.Win+col+size_t(dx);
        size_t wi=((feature*s.C+size_t(channel))*s.K+size_t(dy))*s.K+size_t(dx);
        sum+=int64_t(x[xi])*int64_t(weights[wi]);
      }
  return sum;
}
static void fixtures() {
  require(FLT_RADIX==2 && FLT_MANT_DIG==24 && sizeof(float)==4 && fegetround()==FE_TONEAREST,
          "source binary32/rounding context");
  std::srand(123);MathRand rng(123);
  require(rng.next()==128959393U,"known srand123 first word");
  rng=MathRand(123);
  for(int i=0;i<10000;++i)require(uint32_t(std::rand())==rng.next(),"independent host RNG recurrence context");
  const Shape s{2,3,4,7,6,3};size_t nx=input_size(s),nw=weight_size(s),ny=output_size(s);
  const float sentinel=-7654321.f;
  std::vector<float> x(nx+2,sentinel),w(nw+2,sentinel),y(ny+2,sentinel),reference_y(ny+2,sentinel);
  for(size_t i=0;i<nx;++i)x[i+1]=float(int(i*7%23)-11);
  for(size_t i=0;i<nw;++i)w[i+1]=float(int((i*13+3)%17)-8);
  require(uint64_t(s.C)*s.K*s.K*11*8<(1ULL<<24),"signed fixture absolute partial-sum bound");
  reference<float>(x.data()+1,w.data()+1,reference_y.data()+1,s.N,s.M,s.C,s.K,s.Hin,s.Win,
                   s.Hin-s.K+1,s.Win-s.K+1);
  for(int call=0;call<3;++call) {
    conv3d(x.data()+1,w.data()+1,y.data()+1,s.N,s.M,s.C,s.K,s.Hin,s.Win,s.Hin-s.K+1,s.Win-s.K+1);
    for(size_t i=0;i<ny;++i) {
      int64_t exact=integer_dot(s,x.data()+1,w.data()+1,i);
      require(same(y[i+1],float(exact)),"all asymmetric signed output math");
      require(same(y[i+1],reference_y[i+1]),"separate original source reference");
    }
    require(y.front()==sentinel && y.back()==sentinel,"output guards");
  }
  for(size_t i=0;i<nx;++i)require(x[i+1]==float(int(i*7%23)-11),"all inputs immutable");
  for(size_t i=0;i<nw;++i)require(w[i+1]==float(int((i*13+3)%17)-8),"all weights immutable");
  require(x.front()==sentinel&&x.back()==sentinel&&w.front()==sentinel&&w.back()==sentinel,"input/filter guards");
  const float a[]={0,1,2,3,10,11,12,13,20,21,22,23},b[]={1,2,3,4};float z[6];
  conv3d(a,b,z,1,1,1,2,3,4,2,3);
  const int expected[]={76,86,96,176,186,196};
  for(int i=0;i<6;++i)require(z[i]==expected[i],"known asymmetric unflipped correlation/border");
  float zero[4]={},empty[6];conv3d(a,zero,empty,1,1,1,2,3,4,2,3);
  for(float v:empty)require(v==0,"zero operator");
  const float identity[]={1};float identity_y[12];conv3d(a,identity,identity_y,1,1,1,1,3,4,3,4);
  for(int i=0;i<12;++i)require(identity_y[i]==a[i],"K1 identity");
  // Sparse spatial impulse distinguishes channel/feature layout and filter flip.
  std::fill(x.begin()+1,x.end()-1,0.f);x[1+1*s.Hin*s.Win+2*s.Win+3]=1.f;
  conv3d(x.data()+1,w.data()+1,y.data()+1,s.N,s.M,s.C,s.K,s.Hin,s.Win,s.Hin-s.K+1,s.Win-s.K+1);
  for(size_t i=0;i<ny;++i)require(y[i+1]==float(integer_dot(s,x.data()+1,w.data()+1,i)),"all impulse/zero-batch fields");
  printf("fixtures PASS checks=%llu asymmetric_fields=%zu RNG_words=10000 signed_bound=2376 FP32_exact_limit=16777216\n",
         (unsigned long long)checks,ny);
}
static void preflight() {
  const Shape shapes[]={{32,1,6,32,32,5},{32,6,16,14,14,5},{32,96,256,26,26,5}};
  uint64_t total=0,fields=0;
  for(int i=0;i<3;++i) {
    uint64_t b=bound(shapes[i]);require(b<(1ULL<<24),"full standard exact FP32 partial-sum domain");
    uint64_t bytes=forecast(shapes[i],100);total+=bytes;fields+=1100*output_size(shapes[i]);
    printf("preflight case=%d input=%zu weights=%zu output=%zu terms=%d max_product=360 max_sum=%llu "
           "FP32_partial_exact=YES capture_bytes=%llu physical_calls=1100\n",i,input_size(shapes[i]),
           weight_size(shapes[i]),output_size(shapes[i]),shapes[i].C*25,(unsigned long long)b,(unsigned long long)bytes);
  }
  require(total==110997360ULL && total<200000000ULL,"complete capture budget");
  require(fields==4583321600ULL,"all actual physical output fields");
  printf("preflight PASS capture_total_bytes=%llu actual_output_fields=%llu original_physical_calls=3300 "
         "warmup1000_timed100_each=YES no_production_kernel_run\n",(unsigned long long)total,(unsigned long long)fields);
}
static void read_exact(FILE *f,void *p,size_t bytes) {require(std::fread(p,1,bytes,f)==bytes,"capture truncated");}
static void validate(const char *path) {
  FILE *f=std::fopen(path,"rb");require(f,"capture open");uint64_t outer[4];read_exact(f,outer,sizeof(outer));
  require(outer[0]==0x434f4e5633444331ULL&&outer[1]==1&&outer[2]>0&&outer[2]<=INT_MAX&&outer[3]==2,
          "case header/repeat/phase count");
  Shape first_shape{};int64_t maximum=0;uint64_t observed_calls=0;
  for(int phase=0;phase<2;++phase) {
    uint64_t h[14];read_exact(f,h,sizeof(h));
    require(h[0]==0x5048415345433344ULL&&h[1]==uint64_t(phase)&&h[2]==(phase?outer[2]:1000)&&
            h[12]==32&&h[13]==123,"independent phase/reset/warmup/source datatype");
    for(int j=3;j<=8;++j)require(h[j]>0&&h[j]<=INT_MAX,"phase dimensions");
    Shape s{int(h[3]),int(h[4]),int(h[5]),int(h[6]),int(h[7]),int(h[8])};
    require(s.K<=s.Win&&s.K<=s.Hin,"valid source neighborhood bounds");
    require(h[9]==input_size(s)&&h[10]==weight_size(s)&&h[11]==output_size(s),"all phase array lengths");
    require(bound(s)<(1ULL<<24),"integer-input FP32 exact partial-sum precondition");
    if(!phase)first_shape=s;
    else require(s.N==first_shape.N&&s.C==first_shape.C&&s.M==first_shape.M&&s.Win==first_shape.Win&&
                 s.Hin==first_shape.Hin&&s.K==first_shape.K,"independent phase shapes equal");
    std::vector<float> weights(h[10]),input(h[9]),actual(h[11]),captured_ref(h[11]);
    std::vector<uint32_t> draws(h[10]+h[9]);
    read_exact(f,weights.data(),weights.size()*4);read_exact(f,input.data(),input.size()*4);
    read_exact(f,draws.data(),draws.size()*4);MathRand rng(123);
    for(size_t i=0;i<draws.size();++i) {
      require(draws[i]==rng.next(),"all actual srand123 raw draws/order/reset");++rng_draws;
      float value=i<weights.size()?weights[i]:input[i-weights.size()];
      unsigned modulus=i<weights.size()?31:13;
      require(same(value,float(draws[i]%modulus)),"all actual integer input/weight FP32 bits");
    }
    read_exact(f,actual.data(),actual.size()*4);
    for(uint64_t iteration=0;iteration<h[2];++iteration) {
      uint64_t row[4];read_exact(f,row,sizeof(row));
      require(row[0]==iteration&&row[1]==actual.size()&&row[2]==0&&row[3]==0x4652414d45334431ULL,
              "every actual full-field physical-copy equality ledger");
      actual_fields+=actual.size();++observed_calls;
    }
    read_exact(f,captured_ref.data(),captured_ref.size()*4);uint64_t footer[3];read_exact(f,footer,sizeof(footer));
    require(footer[0]==h[2]&&footer[1]==1&&footer[2]==0x454e445048334431ULL,"phase actual native/reference footer");
    std::vector<float> source(actual.size(),-1.f);
    reference<float>(input.data(),weights.data(),source.data(),s.N,s.M,s.C,s.K,s.Hin,s.Win,
                     s.Hin-s.K+1,s.Win-s.K+1);
    for(size_t out=0;out<actual.size();++out) {
      require(same(source[out],captured_ref[out]),"captured original sourceCPU reference exact bits");
      require(same(actual[out],source[out]),"all actual output vs sourceCPU exact bits");
      int64_t exact=integer_dot(s,input.data(),weights.data(),out);maximum=std::max(maximum,exact);
      require(exact>=0&&uint64_t(exact)<=bound(s),"actual exact integer sum/theoretical bound");
      require(same(actual[out],float(exact)),"independent reversed wide-integer dot every cell exact bits");++math_fields;
    }
    printf("phase_accuracy PASS phase=%d physical_calls=%llu actual_fields=%llu unique_source_math_fields=%zu "
           "FP32_maxsum_bound=%llu source_bits=exact integer_math_bits=exact RNG_reset=verified\n",phase,
           (unsigned long long)h[2],(unsigned long long)(h[2]*actual.size()),actual.size(),(unsigned long long)bound(s));
    std::fflush(stdout);
  }
  require(std::fgetc(f)==EOF,"capture exact EOF");std::fclose(f);
  printf("full_accuracy PASS file=%s physical_calls=%llu actual_fields=%llu unique_math_fields=%llu "
         "RNG_raw_draws=%llu checks=%llu max_actual_integer_sum=%lld source_bit_mismatch=0 math_bit_mismatch=0 "
         "FP32_exact_domain_only no_measured_GPU\n",path,(unsigned long long)observed_calls,
         (unsigned long long)actual_fields,(unsigned long long)math_fields,(unsigned long long)rng_draws,
         (unsigned long long)checks,(long long)maximum);
}
int main(int argc,char **argv) {
  try {
    if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
    else if(argc==2&&!std::strcmp(argv[1],"--preflight"))preflight();
    else if(argc==3&&!std::strcmp(argv[1],"--validate"))validate(argv[2]);
    else {std::fprintf(stderr,"Usage: %s --fixtures | --preflight | --validate ACTUAL_CAPTURE\n",argv[0]);return 1;}
    return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"accuracy FAIL %s checks=%llu\n",e.what(),
         (unsigned long long)checks);return 3;}
}
