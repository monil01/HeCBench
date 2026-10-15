#include "source_cpu.h"
#include "math_oracle.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdint.h>
#include <climits>
#include <algorithm>
static unsigned long long checks, points;
static void require(bool ok,const char *what) {
  ++checks;
  if(!ok){fprintf(stderr,"FAIL %s check=%llu\n",what,checks);exit(1);}
}
static void check_float(const char *path,bool standard) {
  FILE *f=fopen(path,"rb"); require(f!=NULL,"actual native state file present");
  char magic[8]; uint32_t dims[4];
  require(fread(magic,1,8,f)==8 && memcmp(magic,"TSASTA1\0",8)==0 &&
          fread(dims,sizeof(dims),1,f)==1,"state magic/header");
  int width=dims[0],height=dims[1],repeat=dims[2];
  require(dims[3]==4 && width>0 && height>0 && repeat>0 &&
          (long long)width*height<=INT_MAX,"state precision/dimensions");
  if(standard) require(width==1024 && height==1024 && repeat==100,"exact original standard parameters");
  int n=width*height;
  float a,b; require(fread(&a,sizeof(a),1,f)==1 && fread(&b,sizeof(b),1,f)==1,"actual source coefficients");
  float expected_a=cos(.02),expected_b=sin(.02);
  require(memcmp(&a,&expected_a,sizeof(a))==0 && memcmp(&b,&expected_b,sizeof(b))==0,
          "source FP32/FP64 coefficient casts preserved");
  std::vector<float> r(n),im(n),ref_r(n),ref_i(n),sr(n),si(n);
  require(fread(r.data(),sizeof(float),n,f)==(size_t)n &&
          fread(im.data(),sizeof(float),n,f)==(size_t)n &&
          fread(ref_r.data(),sizeof(float),n,f)==(size_t)n &&
          fread(ref_i.data(),sizeof(float),n,f)==(size_t)n && fgetc(f)==EOF,"all native arrays and exact file size");
  fclose(f);
  source_init_float(sr.data(),si.data(),width,height);
  std::vector<std::complex<long double>> math=math_gaussian(width,height);
  for(int rep=0;rep<repeat;++rep) {
    source_step_float(sr.data(),si.data(),a,b,width,height);
    math_step(math,width,height,a,b);
    if((rep+1)%10==0 || rep+1==repeat) {
      printf("float source/math replay physical step %d/%d\n",rep+1,repeat);
      fflush(stdout);
    }
  }
  long double max_math=0,max_native_ref=0;
  for(int k=0;k<n;++k) {
    require(std::isfinite(r[k]) && std::isfinite(im[k]) &&
            std::isfinite(ref_r[k]) && std::isfinite(ref_i[k]),"all actual/native-reference outputs finite");
    require(memcmp(&r[k],&sr[k],sizeof(float))==0 && memcmp(&im[k],&si[k],sizeof(float))==0,
            "full actual output exact vs separate source pair body CPU");
    long double mr=fabsl(r[k]-math[k].real()),mi=fabsl(im[k]-math[k].imag());
    require(mr<=1e-3L && mi<=1e-3L,"full actual output vs independent complex matrix math source abs1e-3");
    // Keep original mixed-float CPU helper discrepancy visible, not precision-fixed.
    long double nr=fabsl((long double)r[k]-ref_r[k]),ni=fabsl((long double)im[k]-ref_i[k]);
    require(nr<=1e-3L && ni<=1e-3L,"full actual native reference source absolute tolerance");
    max_math=std::max(max_math,std::max(mr,mi));
    max_native_ref=std::max(max_native_ref,std::max(nr,ni));
    ++points;
  }
  printf("PASS float: %d full actual points, source CPU bitwise exact; max independent abs %.12Lg, native mixed-reference abs %.12Lg (tol1e-3)\n",
         n,max_math,max_native_ref);
}
static void check_double(const char *path,bool standard) {
  FILE *f=fopen(path,"rb"); require(f!=NULL,"actual native state file present");
  char magic[8]; uint32_t dims[4];
  require(fread(magic,1,8,f)==8 && memcmp(magic,"TSASTA1\0",8)==0 &&
          fread(dims,sizeof(dims),1,f)==1,"state magic/header");
  int width=dims[0],height=dims[1],repeat=dims[2];
  require(dims[3]==8 && width>0 && height>0 && repeat>0 &&
          (long long)width*height<=INT_MAX,"state precision/dimensions");
  if(standard) require(width==1024 && height==1024 && repeat==100,"exact original standard parameters");
  int n=width*height;
  double a,b; require(fread(&a,sizeof(a),1,f)==1 && fread(&b,sizeof(b),1,f)==1,"actual source coefficients");
  double expected_a=cos(.02),expected_b=sin(.02);
  require(memcmp(&a,&expected_a,sizeof(a))==0 && memcmp(&b,&expected_b,sizeof(b))==0,
          "source FP32/FP64 coefficient casts preserved");
  std::vector<double> r(n),im(n),ref_r(n),ref_i(n),sr(n),si(n);
  require(fread(r.data(),sizeof(double),n,f)==(size_t)n &&
          fread(im.data(),sizeof(double),n,f)==(size_t)n &&
          fread(ref_r.data(),sizeof(double),n,f)==(size_t)n &&
          fread(ref_i.data(),sizeof(double),n,f)==(size_t)n && fgetc(f)==EOF,"all native arrays and exact file size");
  fclose(f);
  source_init_double(sr.data(),si.data(),width,height);
  std::vector<std::complex<long double>> math=math_gaussian(width,height);
  for(int rep=0;rep<repeat;++rep) {
    source_step_double(sr.data(),si.data(),a,b,width,height);
    math_step(math,width,height,a,b);
    if((rep+1)%10==0 || rep+1==repeat) {
      printf("double source/math replay physical step %d/%d\n",rep+1,repeat);
      fflush(stdout);
    }
  }
  long double max_math=0,max_native_ref=0;
  for(int k=0;k<n;++k) {
    require(std::isfinite(r[k]) && std::isfinite(im[k]) &&
            std::isfinite(ref_r[k]) && std::isfinite(ref_i[k]),"all actual/native-reference outputs finite");
    require(memcmp(&r[k],&sr[k],sizeof(double))==0 && memcmp(&im[k],&si[k],sizeof(double))==0,
            "full actual output exact vs separate source pair body CPU");
    long double mr=fabsl(r[k]-math[k].real()),mi=fabsl(im[k]-math[k].imag());
    require(mr<=1e-3L && mi<=1e-3L,"full actual output vs independent complex matrix math source abs1e-3");
    // Keep original mixed-float CPU helper discrepancy visible, not precision-fixed.
    long double nr=fabsl((long double)r[k]-ref_r[k]),ni=fabsl((long double)im[k]-ref_i[k]);
    require(nr<=1e-3L && ni<=1e-3L,"full actual native reference source absolute tolerance");
    max_math=std::max(max_math,std::max(mr,mi));
    max_native_ref=std::max(max_native_ref,std::max(nr,ni));
    ++points;
  }
  printf("PASS double: %d full actual points, source CPU bitwise exact; max independent abs %.12Lg, native mixed-reference abs %.12Lg (tol1e-3)\n",
         n,max_math,max_native_ref);
}
int main(int argc,char **argv) {
  if(argc!=3 && !(argc==4 && strcmp(argv[3],"--standard")==0)) {
    fprintf(stderr,"Usage: %s float.state double.state [--standard]\n",argv[0]);return 1;
  }
  bool standard=argc==4;
  check_float(argv[1],standard); check_double(argv[2],standard);
  printf("PASS %llu source/math/finite checks over %llu full actual complex points\n",checks,points);
}
