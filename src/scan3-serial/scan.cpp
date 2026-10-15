#include "scan.hpp"
#include <cstdlib>
#include <stdexcept>
Work work;
// Root-authorized scalar LIBRARY-SEMANTIC adapter. Not a vendor kernel/order
// reconstruction. Each call performs every canonical ascending FP32 addition.
void thrust_scalar(float* out,const float* input,unsigned length) {
  ++work.thrust_calls;
  float prefix=0.f;
  out[0]=prefix;
  for(unsigned i=1;i<length;++i){prefix=prefix+input[i-1];out[i]=prefix;}
  work.additions+=length-1;work.published+=length;
}
size_t cub_workspace_bytes(unsigned length){++work.cub_queries;return size_t(length)*sizeof(float);}
void cub_scalar(float* out,const float* input,unsigned length) {
  size_t bytes=cub_workspace_bytes(length); // Real scalar adapter query, not CUB's unknown storage size.
  float* workspace=static_cast<float*>(std::malloc(bytes));
  if(!workspace)throw std::runtime_error("scalar CUB workspace allocation failed");
  ++work.cub_allocs;++work.cub_calls;
  workspace[0]=0.f;
  for(unsigned i=1;i<length;++i)workspace[i]=workspace[i-1]+input[i-1];
  // Workspace participates in all scan steps and is then actually published.
  for(unsigned i=0;i<length;++i)out[i]=workspace[i];
  work.additions+=length-1;work.workspace_writes+=length;work.published+=length;
  std::free(workspace);++work.cub_frees;
}
