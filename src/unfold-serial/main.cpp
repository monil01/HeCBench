#include "unfold.h"
#include <cerrno>
#include <climits>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static bool positive(const char *s,int *v){char *e;errno=0;long x=std::strtol(s,&e,10);if(errno||e==s||*e||x<1||x>INT_MAX)return false;*v=int(x);return true;}
static bool field(FILE *f,const void *p,size_t n,bool compare){
 if(!compare)return std::fwrite(p,1,n,f)==n;
 const unsigned char *bytes=(const unsigned char*)p;unsigned char buffer[65536];
 while(n){size_t take=n<sizeof(buffer)?n:sizeof(buffer);
  if(std::fread(buffer,1,take,f)!=take||std::memcmp(buffer,bytes,take))return false;
  n-=take;bytes+=take;
 }
 return true;
}
int main(int argc, char **argv) {
  if (argc != 3) {
    std::printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }

  int nelem,repeat;
  if(!positive(argv[1],&nelem)||!positive(argv[2],&repeat)||nelem>INT_MAX-255)return 1;

  const int64_t size = 2;
  const int64_t step = 1;
  const int64_t grad_in_dim_stride = 1;
  const int64_t grad_in_last_dim_stride = 1;
  const int64_t grad_in_dim_size = nelem;
  const int64_t idx_dim = 0;

  const char *fault=std::getenv("UNFOLD_FAIL_ALLOC");
  int fail=fault?std::atoi(fault):0;
  int *grad_in = fail==1?nullptr:(int *)std::malloc((size_t)grad_in_dim_size * sizeof(int));
  int *grad_out = fail==2?nullptr:(int *)std::malloc((size_t)grad_in_dim_size * sizeof(int));
  if (grad_in == NULL || grad_out == NULL) {
    std::free(grad_in);
    std::free(grad_out);
    return 1;
  }

  std::memset(grad_out, 0, (size_t)grad_in_dim_size * sizeof(int));
  std::srand(123);
  for (int64_t i = 0; i < grad_in_dim_size; i++) {
    grad_in[i] = std::rand() % 256;
  }

  int maximum=0;for(int i=0;i<nelem;i++)if(grad_in[i]>maximum)maximum=grad_in[i];
  if(maximum&&repeat>INT_MAX/maximum){std::fprintf(stderr,"cumulative source int overflow domain\n");std::free(grad_in);std::free(grad_out);return 1;}
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    unfold_backward_internal(grad_out, grad_in, idx_dim, size, step,
                             grad_in_dim_stride, grad_in_last_dim_stride,
                             grad_in_dim_size);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of unfold backward kernel: %f (us)\n",
              (time_ns * 1e-3f) / repeat);

  if(std::getenv("UNFOLD_TEST_CORRUPT"))grad_out[0]^=1;
  bool ok=native_check(nelem,repeat,grad_in,grad_out)&&unfold_calls()==unsigned(repeat);
  std::printf("%s\n",ok?"PASS":"FAIL");
  std::printf("physical_calls=%llu\n",(unsigned long long)unfold_calls());
  const char *path=std::getenv("UNFOLD_CAPTURE");
  const char *comparison=std::getenv("UNFOLD_COMPARE");
  if(path&&comparison)return 3;
  if(comparison)path=comparison;
  if(path){
   FILE *f=std::fopen(path,comparison?"rb":"wbx");if(!f)return 3;
   uint64_t h[4]={0x554e464f4c443031ULL,unsigned(nelem),unsigned(repeat),unfold_calls()};
   bool io=field(f,h,sizeof(h),comparison)&&field(f,grad_in,size_t(nelem)*4,comparison)&&field(f,grad_out,size_t(nelem)*4,comparison);
   if(comparison){if(std::fgetc(f)!=EOF||std::ferror(f))io=false;}
   else if(std::fflush(f))io=false;
   if(std::fclose(f))io=false;
   if(!io)return 3;
  }

  std::free(grad_in);
  std::free(grad_out);
  return ok ? 0 : 1;
}
