#include "permute.h"
#include <cerrno>
#include <climits>
#include <cstring>
#include <vector>
#include <exception>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static uint64_t init_draws=0, init_digest=1469598103934665603ULL;
static int allocations=0;
static bool comparing=false;
static float* make_random_float(size_t n) {
  const char *failure=std::getenv("PERMUTE_FAIL_ALLOC");
  if(failure&&++allocations==std::atoi(failure))std::exit(2);
  float* arr = (float*)std::malloc(n * sizeof(float));
  if (!arr) std::exit(1);
  for (size_t i = 0; i < n; i++) {
    arr[i] = ((float)std::rand() / RAND_MAX) * 2.0 - 1.0;
    uint32_t word; std::memcpy(&word,arr+i,4);
    init_digest=(init_digest^word)*1099511628211ULL; ++init_draws;
  }
  return arr;
}

static void validate_result(const float* got, const float* ref, const char* name,
                            size_t n, float tolerance) {
  int faults = 0;
  for (size_t i = 0; i < n; i++) {
    if (!std::isfinite(ref[i])) continue;
    if (!std::isfinite(got[i])) std::exit(1);
    float t_eff = tolerance + std::fabs(ref[i]) * FLT_EPSILON;
    if (std::fabs(ref[i] - got[i]) > t_eff) {
      std::fprintf(stderr, "Mismatch of %s at %zu: CPU_ref: %f vs serial: %f\n",
                   name, i, ref[i], got[i]);
      if (++faults >= 10) std::exit(1);
    }
  }
  if (faults) std::exit(1);
}


static bool positive(const char *s, int *value) {
  char *end; errno=0; long n=std::strtol(s,&end,10);
  if(errno || end==s || *end || n<1 || n>INT_MAX) return false;
  *value=(int)n; return true;
}
static void write_exact(FILE *f,const void *p,size_t n) {
  if(comparing){
    const unsigned char *bytes=(const unsigned char*)p;unsigned char buffer[65536];
    while(n){size_t take=n<sizeof(buffer)?n:sizeof(buffer);
      if(std::fread(buffer,1,take,f)!=take||std::memcmp(buffer,bytes,take))std::exit(3);
      n-=take;bytes+=take;
    }
    return;
  }
  if(std::fwrite(p,1,n,f)!=n) {std::fprintf(stderr,"capture write failed\n");std::exit(3);}
}
int main(int argc, char** argv) {
  if (argc != 3) {
    std::printf("Usage: %s <batch size> <repeat>\n", argv[0]);
    return 1;
  }
  int bsz, repeat_times;
  if(!positive(argv[1],&bsz)||!positive(argv[2],&repeat_times)||bsz>INT_MAX/(3*1024*768)) return 1;
  try {
  const int tdim = 1024;
  const int cdim = 768;
  const int nh = 12;
  size_t s = (size_t)bsz * tdim * cdim;

  float* inp = make_random_float(s * 3);
  float* out = make_random_float(s * 3);
  float* q = make_random_float(s);
  float* k = make_random_float(s);
  float* v = make_random_float(s);
  permuate_cpu(inp, q, k, v, bsz, tdim, cdim, nh);

  const char *path=std::getenv("PERMUTE_CAPTURE");
  const char *comparison=std::getenv("PERMUTE_COMPARE");
  if(path&&comparison)return 3;
  if(comparison){path=comparison;comparing=true;}
  FILE *capture=path?std::fopen(path,comparing?"rb":"wbx"):nullptr;
  if(path&&!capture) return 3;
  uint64_t magic=0x5045524d55544531ULL;
  uint32_t fields[2]={unsigned(bsz),unsigned(repeat_times)};
  if(capture) {
    write_exact(capture,&magic,8);write_exact(capture,fields,8);
    write_exact(capture,&init_draws,8);write_exact(capture,&init_digest,8);
    write_exact(capture,inp,3*s*4);write_exact(capture,q,s*4);
    write_exact(capture,k,s*4);write_exact(capture,v,s*4);
  }
  std::vector<float> first;
  if(capture) first.resize(3*s);
  auto observe=[&](int block,int phase) {
    validate_result(out,q,"q",s,1e-6f);
    validate_result(out+s,k,"k",s,1e-6f);
    validate_result(out+2*s,v,"v",s,1e-6f);
    if(capture) {
      if(phase==0 && block==32) {
        std::memcpy(first.data(),out,3*s*4);write_exact(capture,out,3*s*4);
      } else if(std::memcmp(first.data(),out,3*s*4)) {
        std::fprintf(stderr,"actual output differs from captured first output\n");std::exit(4);
      }
      uint64_t record[3]={uint64_t(block),uint64_t(phase),permute_calls()};
      write_exact(capture,record,sizeof(record));
    }
  };
  int block_sizes[] = {32, 64, 128, 256, 512, 1024};
  for (int block_size : block_sizes) {
    std::printf("Checking block size %d.\n", block_size);
    permute(out, inp, bsz, tdim, cdim, nh, block_size);
    if(block_size==32&&std::getenv("PERMUTE_TEST_NAN"))out[0]=NAN;
    observe(block_size,0);
  }
  std::printf("All results match. Starting benchmarks.\n\n");

  for (int block_size : block_sizes) {
    float elapsed = 0.0f;
    for (int i = 0; i < repeat_times; i++) {
      auto start = std::chrono::high_resolution_clock::now();
      permute(out, inp, bsz, tdim, cdim, nh, block_size);
      auto stop = std::chrono::high_resolution_clock::now();
      std::chrono::duration<float, std::milli> duration = stop - start;
      elapsed += duration.count();
    }
    std::printf("block_size %4d | time %f ms\n", block_size, elapsed / repeat_times);
    observe(block_size,1);
  }

  if(capture) {
    if(comparing&&(std::fgetc(capture)!=EOF||std::ferror(capture)))return 3;
    if(!comparing&&std::fflush(capture)!=0)return 3;
    if(std::fclose(capture)!=0)return 3;
  }
  if(permute_calls()!=6ULL*(unsigned(repeat_times)+1ULL)) return 4;
  std::printf("physical_calls=%llu\n",(unsigned long long)permute_calls());
  std::free(inp);
  std::free(q);
  std::free(k);
  std::free(v);
  std::free(out);
  std::printf("PASS\n");
  return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"allocation/runtime: %s\n",e.what());return 2;}
}
