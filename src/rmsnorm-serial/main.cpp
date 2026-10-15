#include "common.h"
#include "kernel.h"
#include "reference.h"
#include "evidence.h"
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
static bool positive(const char* text,int& value) {
  char* end;errno=0;long v=strtol(text,&end,10);
  if(errno || !*text || *end || v<=0 || v>INT_MAX) return false;
  value=int(v);return true;
}
int main(int argc,char** argv) {
  int N,H,repeat;
  if(argc!=4 || !positive(argv[1],N) || !positive(argv[2],H) || !positive(argv[3],repeat) ||
     uint64_t(N)*H>SIZE_MAX/12) {
    fprintf(stderr,"Usage: %s <number of rows> <number of columns> <repeat>; positive int-safe sizes\n",argv[0]);return 1;
  }
  const char* capture=getenv("RMSNORM_CAPTURE_PREFIX");
  const char* compare=getenv("RMSNORM_COMPARE_PREFIX");
  if(capture && compare) {fprintf(stderr,"Capture/compare mutually exclusive\n");return 1;}
  srand(0);
  size_t size=size_t(N)*H;
  float* inp=make_random_float(size);
  float* gamma=inp?make_random_float(H):nullptr;
  float* out=static_cast<float*>(malloc(size*4));
  float* d_out=static_cast<float*>(malloc(size*4));
  if(!inp || !gamma || !out || !d_out) {
    fprintf(stderr,"Allocation failed\n");free(inp);free(gamma);free(out);free(d_out);return 1;
  }
  int status=0;
  Evidence evidence;
  rmsnorm_forward_cpu(out,inp,gamma,N,H);
  if(capture || compare) {
    char path[4096];
    int len=snprintf(path,sizeof(path),"%s-%d-%d.bin",capture?capture:compare,N,H);
    if(len<0 || size_t(len)>=sizeof(path) ||
       !evidence_open(evidence,path,capture!=nullptr,N,H,repeat,inp,gamma,out)) {
      fprintf(stderr,"Evidence input/reference setup failed\n");status=1;
    }
  }
  int block_sizes[]={32,64,128,256,512,1024};
  if(!status) {
    for(int block_size:block_sizes) {
      printf("Checking block size %d.\n",block_size);
      rmsnorm_forward_kernel(inp,gamma,d_out,N,H,1e-5f,block_size);
      if(!validate_result(d_out,out,"out",size,1e-5f)) {status=2;break;}
      rmsnorm_forward_kernel2(inp,gamma,d_out,N,H,1e-5f,block_size);
      if(!validate_result(d_out,out,"out",size,1e-5f)) {status=2;break;}
    }
  }
  if(!status) printf("All results match. Starting benchmarks.\n\n");
  if(!status) for(int block_size:block_sizes) {
    auto start=std::chrono::high_resolution_clock::now();
    for(int i=0;i<repeat;i++) {
      rmsnorm_forward_kernel(inp,gamma,d_out,N,H,1e-5f,block_size);
    }
    auto stop=std::chrono::high_resolution_clock::now();
    std::chrono::duration<float,std::milli> duration=stop-start;
    float elapsed_time=duration.count();elapsed_time=elapsed_time/repeat;
    size_t memory_ops=(2*size+H)*4;
    float memory_bandwidth=memory_ops/elapsed_time/1e6;
    printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n",block_size,elapsed_time,memory_bandwidth);
    if(!validate_result(d_out,out,"final timed out",size,1e-5f) ||
       !evidence_timed(evidence,1,block_size,d_out)) {status=2;break;}
    fflush(stdout);
  }
  if(!status) printf("\n");
  if(!status) for(int block_size:block_sizes) {
    auto start=std::chrono::high_resolution_clock::now();
    for(int i=0;i<repeat;i++) {
      rmsnorm_forward_kernel2(inp,gamma,d_out,N,H,1e-5f,block_size);
    }
    auto stop=std::chrono::high_resolution_clock::now();
    std::chrono::duration<float,std::milli> duration=stop-start;
    float elapsed_time=duration.count();elapsed_time=elapsed_time/repeat;
    size_t memory_ops=(2*size+H)*4;
    float memory_bandwidth=memory_ops/elapsed_time/1e6;
    printf("block_size %4d | time %.4f ms | bandwidth %.2f GB/s\n",block_size,elapsed_time,memory_bandwidth);
    if(!validate_result(d_out,out,"final timed out",size,1e-5f) ||
       !evidence_timed(evidence,2,block_size,d_out)) {status=2;break;}
    fflush(stdout);
  }
  if(!evidence_close(evidence) && !status) status=1;
  free(out);free(d_out);free(inp);free(gamma);
  printf("%s\n",status?"FAIL":"PASS");return status;
}
