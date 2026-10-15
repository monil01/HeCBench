// Independent direct-trigonometric math and source-CUDA exact comparisons.
#include <vector>
#include <algorithm>
#define main benchmark_main
#include "main.cpp"
#undef main
#include "source_cuda.h"

static constexpr int scalar_count=33554432;
static constexpr size_t field_bytes=static_cast<size_t>(scalar_count)*sizeof(double);
static void need(bool yes,const char* why) {
  if(!yes) {fprintf(stderr,"FAIL: %s\n",why); exit(1);}
}
static void call(int stage,const double* in,double* out,int first=0,int last=16384) {
  if(stage==0) ker_zmddft_fwd_256x256x256_cu0(d,in,out,first,last);
  else if(stage==1) ker_zmddft_fwd_256x256x256_cu1(d,in,out,first,last);
  else ker_zmddft_fwd_256x256x256_cu2(d,in,out,first,last);
}
static void source(int stage,const double* in,double* out,int first=0,int last=16384) {
  if(stage==0) source_cuda::stage0(in,out,first,last);
  else if(stage==1) source_cuda::stage1(in,out,first,last);
  else source_cuda::stage2(in,out,first,last);
}
static void fixtures() {
  const long double pi=acosl(-1.L);
  long double cosine[256],sine[256];
  for(int k=0;k<256;++k) {cosine[k]=cosl(-2*pi*k/256); sine[k]=sinl(-2*pi*k/256);}
  const int order[16]={0,8,4,12,1,9,5,13,2,10,6,14,3,11,7,15};
  long double max_twiddle=0;
  for(int row=0;row<16;++row) for(int j=0;j<16;++j) {
    const int exponent=(row*order[j])%256;
    max_twiddle=std::max(max_twiddle,fabsl(d[row*32+2*j]-cosine[exponent]));
    max_twiddle=std::max(max_twiddle,fabsl(d[row*32+2*j+1]-sine[exponent]));
  }
  need(max_twiddle<2e-16L,"all 256 complex twiddles independently generated roots of unity");
  // Full physical address domain, sparse touched teams: no smaller production
  // shape or alternate butterfly code. Includes first, middle and last team.
  double* input=static_cast<double*>(calloc(scalar_count,sizeof(double)));
  double* output=static_cast<double*>(calloc(scalar_count,sizeof(double)));
  double* expected=static_cast<double*>(calloc(scalar_count,sizeof(double)));
  need(input && output && expected,"fixture physical address allocations");
  double max_abs=0; long double max_energy=0;
  size_t values=0;
  for(int stage=0;stage<3;++stage) for(int team:{0,17,16383}) for(int kind=0;kind<5;++kind) {
    for(int group=0;group<4;++group) for(int j=0;j<256;++j) {
      double real=0,imag=0;
      if(kind==1) {if(j==13+group*17) {real=1;imag=-.25;}}
      else if(kind==2) {real=.125+group;imag=-.375;}
      else if(kind==3) {const long double a=2*pi*(11+group)*j/256; real=cosl(a);imag=sinl(a);}
      else if(kind==4) {real=((j*37+group*13)%997)/1024.; imag=((j*53+group*23)%991)/1024.;}
      const int index=2048*team+512*group+2*j;
      input[index]=real; input[index+1]=imag;
    }
    call(stage,input,output,team,team+1);
    source(stage,input,expected,team,team+1);
    for(int group=0;group<4;++group) {
      long double input_energy=0,output_energy=0;
      for(int j=0;j<256;++j) {
        const int index=2048*team+512*group+2*j;
        input_energy+=static_cast<long double>(input[index])*input[index]+static_cast<long double>(input[index+1])*input[index+1];
      }
      for(int k=0;k<256;++k) {
        long double real=0,imag=0;
        for(int j=0;j<256;++j) {
          const int index=2048*team+512*group+2*j,angle=(j*k)%256;
          real+=input[index]*cosine[angle]-input[index+1]*sine[angle];
          imag+=input[index]*sine[angle]+input[index+1]*cosine[angle];
        }
        const size_t target=2*(static_cast<size_t>(k)*65536+4*team+group);
        need(memcmp(output+target,expected+target,2*sizeof(double))==0,"all selected actual fields vs ORIGINAL CUDA arithmetic bit-exact");
        const double delta=static_cast<double>(std::max(fabsl(output[target]-real),fabsl(output[target+1]-imag)));
        max_abs=std::max(max_abs,delta);
        need(std::isfinite(output[target]) && std::isfinite(output[target+1]) && delta<1e-9,"independent direct 256-term complex DFT per selected line");
        output_energy+=static_cast<long double>(output[target])*output[target]+static_cast<long double>(output[target+1])*output[target+1];
        if(kind==0) need(output[target]==0 && output[target+1]==0,"zero linearity");
        if(kind==2 && k!=0) need(output[target]==0 && output[target+1]==0,"constant has only DC");
        values+=2;
      }
      const long double relative=fabsl(output_energy-256*input_energy)/std::max(1.L,256*input_energy);
      max_energy=std::max(max_energy,relative); need(relative<1e-12L,"unnormalized Parseval energy");
    }
  }
  free(input);free(output);free(expected);
  printf("fixtures PASS: 3 stages x3 boundary teams x5 zero/impulse/constant/mode/random cases; "
    "source_bitexact=%zu doubles; independent_direct_DFT max_abs=%.17g; Parseval_rel=%.9Lg; twiddle_abs=%.9Lg\n",
    values,max_abs,max_energy,max_twiddle);
}
static void readfield(const std::string& path,double* data) {
  FILE* fp=fopen(path.c_str(),"rb"); need(fp,"open actual field");
  need(fread(data,1,field_bytes,fp)==field_bytes && fgetc(fp)==EOF,"exact full original field schema");
  need(fclose(fp)==0,"close actual field");
}
static void full(const char* directory) {
  const std::string dir=std::string(directory)+"/";
  double* input=static_cast<double*>(malloc(field_bytes));
  double* actual=static_cast<double*>(malloc(field_bytes));
  double* expected=static_cast<double*>(malloc(field_bytes));
  need(input&&actual&&expected,"full actual source comparison allocations");
  readfield(dir+"x.bin",input);
  std::mt19937 engine(scalar_count); std::uniform_real_distribution<double> dist(0.,1.);
  for(int i=0;i<scalar_count;++i) {double value=dist(engine);need(memcmp(input+i,&value,8)==0,"all original MT19937/uniform-double input variates");}
  const char* outputs[]={"p1.bin","p2.bin","y.bin"};
  for(int stage=0;stage<3;++stage) {
    source(stage,input,expected);
    readfield(dir+outputs[stage],actual);
    need(memcmp(actual,expected,field_bytes)==0,"ALL actual stage fields vs original CUDA source CPU bit-exact");
    double max_abs=0,sum=0;
    for(int i=0;i<scalar_count;++i) {need(std::isfinite(actual[i]),"every actual field finite"); max_abs=std::max(max_abs,fabs(actual[i])); sum+=actual[i];}
    printf("source full stage%d PASS doubles=%d bitexact max_abs=%.17g sequential_sum=%.17g\n",stage,scalar_count,max_abs,sum); fflush(stdout);
    std::swap(input,actual);
  }
  free(input);free(actual);free(expected);
  printf("FULL SOURCE PASS: x RNG33554432 and p1/p2/y 100663296 original-CUDA-source bit-exact finite doubles\n");
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==2) full(argv[1]); else need(argc==1,"verify [standard evidence directory]");
}
