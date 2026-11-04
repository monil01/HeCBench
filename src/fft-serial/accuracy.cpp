// Separate source-fidelity and direct-DFT mathematics; never in native timing.
#define main fft_benchmark_main
#include "main.cpp"
#undef main
#include "source_inverse.h"
#include <cmath>
#include <cstdint>
#include <string>

struct Wide { long double x,y; };
static unsigned long long checks=0, failures=0, source_components=0, dft_components=0;
static unsigned long long source_bit_failures=0, math_exceedances=0;
static long double max_forward=0,max_inverse=0,max_final=0,max_parseval=0;
static Wide* matrix;
static void require(bool good,const char* label,unsigned long long index=0)
{
  ++checks;
  if(!good) { if(failures<12) fprintf(stderr,"FAIL %s index=%llu\n",label,index); ++failures; }
}
static void close_value(T value,long double expected,long double& maximum,
                        const char* label,unsigned long long index=0)
{
  long double error=std::fabs(static_cast<long double>(value)-expected);
  maximum=std::fmax(maximum,error);
  if (!std::isfinite(value) || error>EPISON) ++math_exceedances;
  require(std::isfinite(value) && error<=EPISON,label,index);
}
static void exact(const T2* a,const T2* b,unsigned long long base=0)
{
  for(int j=0;j<512;++j) {
    source_bit_failures+=(memcmp(&a[j].x,&b[j].x,sizeof(T))!=0);
    source_bit_failures+=(memcmp(&a[j].y,&b[j].y,sizeof(T))!=0);
    require(memcmp(&a[j].x,&b[j].x,sizeof(T))==0,"source real bits",base+j);
    require(memcmp(&a[j].y,&b[j].y,sizeof(T))==0,"source imag bits",base+j);
    source_components+=2;
  }
}
static void initialize_math()
{
  matrix=new Wide[512*512];
  const long double pi=std::acos(-1.0L);
  for(int k=0;k<512;++k) for(int n=0;n<512;++n) {
    long double angle=-2*pi*((k*n)%512)/512;
    matrix[k*512+n]={std::cos(angle),std::sin(angle)};
  }
}
// Direct dense definition, no butterfly/FFT-library/production-twiddle reuse.
// Cached coefficients ONLY in validation; every term of every DFT is evaluated.
static void dft(const T2* input,Wide* output,bool inverse)
{
  for(int k=0;k<512;++k) {
    long double real=0,imag=0;
    for(int n=0;n<512;++n) {
      Wide w=matrix[k*512+n];
      if(inverse) w.y=-w.y;
      real+=static_cast<long double>(input[n].x)*w.x-static_cast<long double>(input[n].y)*w.y;
      imag+=static_cast<long double>(input[n].x)*w.y+static_cast<long double>(input[n].y)*w.x;
    }
    if(inverse) { real/=512; imag/=512; }
    output[k]={real,imag};
  }
}
static void compare_dft(const T2* input,const T2* output,bool inverse,unsigned long long base=0)
{
  Wide expected[512];
  dft(input,expected,inverse);
  long double& maximum=inverse?max_inverse:max_forward;
  for(int k=0;k<512;++k) {
    close_value(output[k].x,expected[k].x,maximum,inverse?"direct inverse real":"direct forward real",base+k);
    close_value(output[k].y,expected[k].y,maximum,inverse?"direct inverse imag":"direct forward imag",base+k);
    dft_components+=2;
  }
}
static void parseval(const T2* input,const T2* output)
{
  long double a=0,b=0;
  for(int i=0;i<512;++i) {
    a+=static_cast<long double>(input[i].x)*input[i].x+static_cast<long double>(input[i].y)*input[i].y;
    b+=static_cast<long double>(output[i].x)*output[i].x+static_cast<long double>(output[i].y)*output[i].y;
  }
  long double relative=std::fabs(b-512*a)/std::fmax(1.0L,512*a);
  max_parseval=std::fmax(max_parseval,relative);
  require(relative<=EPISON,"Parseval relative energy");
}
static void fixtures()
{
  T2 input[512],work[512],reference[512],frequency[512],inverse[512];
  for(int impulse=0;impulse<512;++impulse) {
    memset(input,0,sizeof(input));
    input[impulse]={static_cast<T>(0.75),static_cast<T>(-0.25)};
    memcpy(work,input,sizeof(input)); memcpy(reference,input,sizeof(input));
    fft1D_512(work,1); fft1D_512_reference<64>(reference,1); exact(work,reference);
    for(int k=0;k<512;++k) {
      Wide w=matrix[k*512+impulse];
      close_value(work[k].x,0.75L*w.x+0.25L*w.y,max_forward,"all impulse real");
      close_value(work[k].y,0.75L*w.y-0.25L*w.x,max_forward,"all impulse imag");
    }
    parseval(input,work);
    ifft1D_512(work,1); ifft1D_512_source_reference(reference,1); exact(work,reference);
    for(int j=0;j<512;++j) {
      close_value(work[j].x,input[j].x,max_inverse,"all impulse roundtrip real");
      close_value(work[j].y,input[j].y,max_inverse,"all impulse roundtrip imag");
    }
  }
  for(int bin=0;bin<512;++bin) {
    for(int n=0;n<512;++n) {
      Wide w=matrix[bin*512+n];
      frequency[n]={static_cast<T>(w.x),static_cast<T>(-w.y)};
    }
    memcpy(work,frequency,sizeof(work)); memcpy(reference,frequency,sizeof(work));
    fft1D_512(work,1); fft1D_512_reference<64>(reference,1); exact(work,reference);
    for(int k=0;k<512;++k) {
      close_value(work[k].x,k==bin?512:0,max_forward,"all positive-frequency real",bin*512+k);
      close_value(work[k].y,0,max_forward,"all positive-frequency imag",bin*512+k);
    }
    parseval(frequency,work);
    // Isolated inverse of the known frequency, not only a roundtrip.
    memcpy(inverse,frequency,sizeof(inverse)); memcpy(reference,frequency,sizeof(reference));
    ifft1D_512(inverse,1); ifft1D_512_source_reference(reference,1); exact(inverse,reference);
    for(int n=0;n<512;++n) {
      close_value(inverse[n].x,n==(512-bin)%512?1:0,max_inverse,"known isolated inverse real");
      close_value(inverse[n].y,0,max_inverse,"known isolated inverse imag");
    }
  }
  for(int test=0;test<8;++test) {
    for(int n=0;n<512;++n) {
      if(test==0) input[n]={0,0};
      else if(test==1) input[n]={static_cast<T>(0.5),static_cast<T>(-0.75)};
      else if(test==2) input[n]={(n&1)?static_cast<T>(-0.25):static_cast<T>(0.25),0};
      else if(test==3) input[n]={static_cast<T>((n%17-8)/16.0),static_cast<T>((n%31-15)/32.0)};
      else input[n]={static_cast<T>(sinf((test*512+n)/13.0f)),static_cast<T>(cosf((test*512+n)/23.0f))};
    }
    memcpy(work,input,sizeof(work)); memcpy(reference,input,sizeof(reference));
    fft1D_512(work,1); fft1D_512_reference<64>(reference,1); exact(work,reference);
    compare_dft(input,work,false); parseval(input,work);
    memcpy(inverse,input,sizeof(inverse)); memcpy(reference,input,sizeof(reference));
    ifft1D_512(inverse,1); ifft1D_512_source_reference(reference,1); exact(inverse,reference);
    compare_dft(input,inverse,true);
  }
  // Multiple teams, no cross-batch publication or writes outside valid extent.
  const int teams=3;
  T2 guarded[teams*512+2],reference_many[teams*512];
  guarded[0]={123,456}; guarded[teams*512+1]={-321,-654};
  for(int i=0;i<teams*512;++i) guarded[i+1]={static_cast<T>((i%97-48)/64.0),static_cast<T>((i%53-26)/32.0)};
  memcpy(reference_many,guarded+1,sizeof(reference_many));
  fft1D_512(guarded+1,teams); fft1D_512_reference<64>(reference_many,teams);
  for(int n=0;n<teams;++n) exact(guarded+1+n*512,reference_many+n*512);
  ifft1D_512(guarded+1,teams); ifft1D_512_source_reference(reference_many,teams);
  for(int n=0;n<teams;++n) exact(guarded+1+n*512,reference_many+n*512);
  require(guarded[0].x==123 && guarded[0].y==456 && guarded[teams*512+1].x==-321 && guarded[teams*512+1].y==-654,"batch guards");
  fft1D_512(guarded+1,0); ifft1D_512(guarded+1,0);
  require(guarded[0].x==123 && guarded[teams*512+1].y==-654,"zero teams");
  printf("fixtures scalar_bytes=%zu impulses=512 frequencies=512 dense_DFT_cases=8 directions=2 guarded_teams=3 max_forward_abs=%.12Lg max_inverse_abs=%.12Lg max_Parseval_relative=%.12Lg\n",
         sizeof(T),max_forward,max_inverse,max_parseval);
}
static FILE* open_file(const std::string& directory,const char* name,long bytes)
{
  std::string path=directory+"/"+name;
  FILE* f=fopen(path.c_str(),"rb");
  if(!f) { perror(path.c_str()); exit(2); }
  if(fseek(f,0,SEEK_END) || ftell(f)!=bytes || fseek(f,0,SEEK_SET)) { fprintf(stderr,"Wrong capture shape: %s\n",path.c_str()); exit(2); }
  return f;
}
static void read_batch(FILE* f,T2* values)
{
  if(fread(values,sizeof(T2),512,f)!=512) { fprintf(stderr,"Truncated actual FFT capture\n"); exit(2); }
}
static void actual(const std::string& directory)
{
  const long bytes=256L*1024*1024;
  const int n=bytes/sizeof(T2), teams=n/512, half=n/2;
  FILE* input_file=open_file(directory,"input.bin",bytes);
  FILE* forward_file=open_file(directory,"forward.bin",bytes);
  FILE* inverse_file=open_file(directory,"inverse.bin",bytes);
  FILE* final_file=open_file(directory,"final.bin",bytes);
  max_forward=0; max_inverse=0; max_final=0; max_parseval=0;
  unsigned long long before=checks;
  for(int team=0;team<teams;++team) {
    T2 input[512],forward[512],inverse[512],final[512],reference[512];
    read_batch(input_file,input); read_batch(forward_file,forward);
    read_batch(inverse_file,inverse); read_batch(final_file,final);
    for(int k=0;k<512;++k) {
      int j=(team*512+k)%half;
      T2 expected={sinf(j/powf(10000,j%768/384)),cosf(j/powf(10000,j%768/384))};
      require(memcmp(&input[k],&expected,sizeof(T2))==0,"all actual authentic input bits",team*512+k);
    }
    memcpy(reference,input,sizeof(input));
    fft1D_512_reference<64>(reference,1); exact(forward,reference,team*512);
    ifft1D_512_source_reference(reference,1); exact(inverse,reference,team*512);
    // Replay EVERY original physical transform, never memoize a prior batch.
    for(int pass=0;pass<100;++pass) {
      fft1D_512_reference<64>(reference,1);
      ifft1D_512_source_reference(reference,1);
    }
    exact(final,reference,team*512);
    compare_dft(input,forward,false,team*512);
    compare_dft(forward,inverse,true,team*512);
    parseval(input,forward);
    for(int k=0;k<512;++k) {
      close_value(final[k].x,input[k].x,max_final,"all actual100pairs identity real",team*512+k);
      close_value(final[k].y,input[k].y,max_final,"all actual100pairs identity imag",team*512+k);
    }
    if((team+1)%1024==0) { printf("actual progress teams=%d/%d\n",team+1,teams); fflush(stdout); }
  }
  require(fgetc(input_file)==EOF && fgetc(forward_file)==EOF && fgetc(inverse_file)==EOF && fgetc(final_file)==EOF,"all capture EOF");
  require(fclose(input_file)==0 && fclose(forward_file)==0 && fclose(inverse_file)==0 && fclose(final_file)==0,"capture close");
  printf("actual scalar_bytes=%zu teams=%d complex_per_state=%d captured_states=4 captured_bytes=%ld source_replay_pairs_per_team=101 all_components_checked=true actual_checks=%llu max_forward_DFT_abs=%.12Lg max_inverse_DFT_abs=%.12Lg max_final_identity_abs=%.12Lg max_Parseval_relative=%.12Lg\n",
         sizeof(T),teams,n,bytes*4,checks-before,max_forward,max_inverse,max_final,max_parseval);
}
int main(int argc,char** argv)
{
  if(argc!=2) { fprintf(stderr,"Usage: %s --fixtures|full-capture-directory\n",argv[0]); return 2; }
  initialize_math();
  fixtures();
  if(strcmp(argv[1],"--fixtures")!=0) actual(argv[1]);
  delete[] matrix;
  printf("%s checks=%llu failures=%llu source_components=%llu direct_DFT_components=%llu source_bit_failures=%llu math_exceedances=%llu\n",
         failures?"FAIL":"PASS",checks,failures,source_components,dft_components,source_bit_failures,math_exceedances);
  return failures?1:0;
}
