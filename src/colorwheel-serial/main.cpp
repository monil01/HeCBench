#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <vector>
#include "compute_color.hpp"

// Literal OMP collapsed-loop body, with a physical call boundary to prevent
// interprocedural invariant hoisting. Wheel construction stays inside each pixel.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline,noipa))
#endif
static void render(float truerange,int size,float range,uchar *d_pix) {
  const int half_size=size/2;
  for(int y=0;y<size;++y) {
    for(int x=0;x<size;++x) {
      float fx=(float)x/(float)half_size*range-range;
      float fy=(float)y/(float)half_size*range-range;
      if(x!=half_size && y!=half_size) {
        size_t idx=((size_t)y*size+x)*3;
        computeColor(fx/truerange,fy/truerange,d_pix+idx);
      }
    }
  }
}
static void write_actual(FILE *f,const void *p,size_t bytes) {
  if(f && fwrite(p,1,bytes,f)!=bytes) {perror("colorwheel capture write");std::exit(2);}
}
int main(int argc,char **argv) {
  if(argc!=4) {printf("Usage: %s <range> <size> <repeat>\n",argv[0]);return 1;}
  const float truerange=atof(argv[1]);
  const int size=atoi(argv[2]),repeat=atoi(argv[3]);
  float range=1.04f*truerange;
  if(!std::isfinite(truerange) || truerange==0 || !std::isfinite(range) ||
     size<=1 || (int64_t)size*size>INT32_MAX || repeat<=0) return 1;
  const int half_size=size/2;
  const size_t imgSize=(size_t)size*size*3;
  FILE *capture=nullptr;
  if(const char *path=getenv("COLORWHEEL_CAPTURE")) {
    capture=fopen(path,"wbx");
    if(!capture) {perror("colorwheel capture exclusive open");return 2;}
  }
  std::vector<uchar> pix(imgSize,0),d_pix(imgSize,0),first(capture?imgSize:0);
  // Original initialized host gold loop.
  for(int y=0;y<size;++y) {
    for(int x=0;x<size;++x) {
      float fx=(float)x/(float)half_size*range-range;
      float fy=(float)y/(float)half_size*range-range;
      if(x==half_size || y==half_size) continue;
      size_t idx=((size_t)y*size+x)*3;
      computeColor(fx/truerange,fy/truerange,pix.data()+idx);
    }
  }
  const uint64_t header[]={0x434f4c4f52303031ULL,(uint64_t)size,(uint64_t)repeat};
  write_actual(capture,header,sizeof(header));
  write_actual(capture,&truerange,4);write_actual(capture,&range,4);
  write_actual(capture,pix.data(),imgSize);
  printf("Start execution on a device\n");
  std::chrono::nanoseconds elapsed(0);
  auto overall_start=std::chrono::steady_clock::now();
  for(int i=0;i<repeat;++i) {
    auto start=capture?std::chrono::steady_clock::now():overall_start;
    render(truerange,size,range,d_pix.data());
    if(capture) {
      elapsed+=std::chrono::steady_clock::now()-start;
      if(i==0) {
        first=d_pix;
        write_actual(capture,d_pix.data(),imgSize); // ACTUAL first result.
      }
      if(memcmp(d_pix.data(),first.data(),imgSize)!=0) {
        fprintf(stderr,"colorwheel capture full actual frame mismatch call%d\n",i);return 2;
      }
      const uint64_t ledger[]={(uint64_t)i,(uint64_t)imgSize,0};
      write_actual(capture,ledger,sizeof(ledger));
    }
  }
  if(!capture) elapsed=std::chrono::steady_clock::now()-overall_start;
  printf("Average kernel execution time : %f (ms)\n",(elapsed.count()*1e-6f)/repeat);
  // Authorized repair: OMP reads uninitialized res. Compare initialized actual
  // d_pix against initialized source gold instead, as CUDA's copied res does.
  const int tolerance=1;
  int fail=0,max_error=0;
  for(size_t i=0;i<imgSize;++i) {
    int e=std::abs(static_cast<int>(d_pix[i])-static_cast<int>(pix[i]));
    if(e>tolerance) {fail=1;if(e>max_error) max_error=e;}
  }
  if(fail) printf("Verification failed. Maximum error between host and device results: %d\n",max_error);
  else printf("PASS\n");
  const uint64_t footer[]={(uint64_t)!fail,(uint64_t)max_error};
  write_actual(capture,footer,sizeof(footer));
  if(capture && fclose(capture)) {perror("colorwheel capture close");return 2;}
  return 0; // Original stdout-only failure convention.
}
