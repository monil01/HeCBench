#include <chrono>
#include "io.h"
#include "kernels.h"
#include "reference.h"

int main(int argc,char** argv) {
  int repeat;
  if(argc!=3 || !positive_repeat(argv[2],repeat)) {
    printf("Usage: %s <path to filename> <repeat> (positive integer)\n",argv[0]);
    return 1;
  }
  const int n=26280,K=21,M=10000;
  std::vector<double> alphas;
  if(!load_csv(argv[1],n,K,alphas)) {
    fprintf(stderr,"Error: expected %d rows of %d finite comma-separated values\n",n,K);
    return 1;
  }
  std::vector<double> rands=normal_draws(M,K);
  std::vector<double> probs((size_t)n*K),probs_ref((size_t)n*K);
  FILE* capture=nullptr;
  if(const char* name=getenv("MCPR_CAPTURE")) {
    capture=fopen(name,"wb");
    if(!capture) { fprintf(stderr,"cannot open capture\n"); return 2; }
    int header[5]={0x4d435052,n,K,M,repeat};
    if(fwrite(header,sizeof(int),5,capture)!=5) return 2;
    write_array(capture,alphas); write_array(capture,rands);
  }
  std::vector<double> counts(capture ? probs.size() : 0);
  std::vector<double> refcounts(capture ? probs.size() : 0);
  double* count_ptr=capture ? counts.data() : nullptr;
  double* refcount_ptr=capture ? refcounts.data() : nullptr;
  reference(alphas.data(),rands.data(),probs_ref.data(),n,K,M,refcount_ptr);
  if(capture) { write_array(capture,probs_ref); write_array(capture,refcounts); }
  bool ok=true;
  for(int stage=1;stage<=3;++stage) {
    if(stage==2) {
      std::vector<double> t_rands=transpose(rands,K,M);
      std::vector<double> t_alphas=transpose(alphas,K,n);
      reference_unitStrides(t_alphas.data(),t_rands.data(),probs_ref.data(),n,K,M,refcount_ptr);
      // Same source physical transpose/copy, before timing.
      std::memcpy(rands.data(),t_rands.data(),rands.size()*sizeof(double));
      std::memcpy(alphas.data(),t_alphas.data(),alphas.size()*sizeof(double));
      if(capture) {
        write_array(capture,alphas); write_array(capture,rands);
        write_array(capture,probs_ref); write_array(capture,refcounts);
      }
    }
    int threads=stage==3 ? 96 : 192;
    int blocks=(n+threads-1)/threads;
    long long elapsed=0;
    for(int rep=0;rep<repeat;++rep) {
      auto start=std::chrono::steady_clock::now();
      if(stage==1) compute_probs(alphas.data(),rands.data(),probs.data(),n,K,M,threads,blocks,count_ptr);
      else if(stage==2) compute_probs_unitStrides(alphas.data(),rands.data(),probs.data(),n,K,M,threads,blocks,count_ptr);
      else compute_probs_unitStrides_sharedMem(alphas.data(),rands.data(),probs.data(),n,K,M,threads,blocks,count_ptr);
      auto end=std::chrono::steady_clock::now();
      elapsed+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
      if(capture) {
        int record[2]={stage,rep};
        if(fwrite(record,sizeof(int),2,capture)!=2) return 2;
        write_array(capture,probs); write_array(capture,counts);
        fflush(capture);
      }
    }
    const char* name=stage==1 ? "compute_probs" : stage==2 ? "compute_probs_unitStrides" : "compute_probs_unitStrides_sharedMem";
    printf("Average execution time of %s kernel: %f (s)\n",name,(elapsed*1e-9f)/repeat);
    ok=verify(probs.data(),probs_ref.data(),(int)probs.size()) && ok;
    fflush(stdout);
  }
  if(capture && fclose(capture)!=0) return 2;
  return ok ? 0 : 3;
}
