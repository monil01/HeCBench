// Diagnostic-only direct CPU lowering of six existing CUDA kernel templates.
// Launch indices are explicit; source undefined scratch seeded zero as documented.
#ifndef ATOMIC_SOURCE_CPU_H
#define ATOMIC_SOURCE_CPU_H
namespace source_cpu {
template <typename T>
void BlockRangeAtomicOnGlobalMem(T* data, int n)
{
  if (n <= 0) return;
  const unsigned int blockDim_x = 256;
  const unsigned int gridDim_x = n < 256 ? 1u : n / 256;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
    
      unsigned int tid = (blockIdx_x * blockDim_x) + threadIdx_x;
      for ( unsigned int i = tid; i < n; i += blockDim_x*gridDim_x){
        *(data+threadIdx_x) += (T)1;  //arbitrary number to add
      }
    }
  }
}

template <typename T>
void WarpRangeAtomicOnGlobalMem(T* data, int n)
{
  if (n <= 0) return;
  const unsigned int blockDim_x = 256;
  const unsigned int gridDim_x = n < 256 ? 1u : n / 256;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
    
      unsigned int tid = (blockIdx_x * blockDim_x) + threadIdx_x;
      for ( unsigned int i = tid; i < n; i += blockDim_x*gridDim_x){
        *(data+(i & 0x1F)) += (T)1; //arbitrary number to add
      }
    }
  }
}

template <typename T>
void SingleRangeAtomicOnGlobalMem(T* data, int offset, int n)
{
  if (n <= 0) return;
  const unsigned int blockDim_x = 256;
  const unsigned int gridDim_x = n < 256 ? 1u : n / 256;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
    
      unsigned int tid = (blockIdx_x * blockDim_x) + threadIdx_x;
      for ( unsigned int i = tid; i < n; i += blockDim_x*gridDim_x){
        *(data+offset) += (T)1;    //arbitrary number to add
      }
    }
  }
}

template <typename T>
void BlockRangeAtomicOnSharedMem(T* data, int n)
{
  if (n <= 0) return;
  const unsigned int blockDim_x = 256;
  const unsigned int gridDim_x = n < 256 ? 1u : n / 256;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    T smem_data[BLOCK_SIZE] = {};
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
    
      unsigned int tid = (blockIdx_x * blockDim_x) + threadIdx_x;
      for ( unsigned int i = tid; i < n; i += blockDim_x*gridDim_x){
        *(smem_data+threadIdx_x) += (T)1;
      }
      if (blockIdx_x == gridDim_x)
        data[threadIdx_x] = smem_data[threadIdx_x];
    }
    for (unsigned int slot=0; slot<256; ++slot)
      source_sample(3, blockIdx_x, slot, (long double)smem_data[slot]);
  }
}

template <typename T>
void WarpRangeAtomicOnSharedMem(T* data, int n)
{
  if (n <= 0) return;
  const unsigned int blockDim_x = 256;
  const unsigned int gridDim_x = n < 256 ? 1u : n / 256;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    T smem_data[32] = {};
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
    
      unsigned int tid = (blockIdx_x * blockDim_x) + threadIdx_x;
      for ( unsigned int i = tid; i < n; i += blockDim_x*gridDim_x){
        *(smem_data+(i & 0x1F)) += (T)1;
      }
      if (blockIdx_x == gridDim_x && threadIdx_x < 0x1F)
        data[threadIdx_x] = smem_data[threadIdx_x];
    }
    for (unsigned int slot=0; slot<32; ++slot)
      source_sample(4, blockIdx_x, slot, (long double)smem_data[slot]);
  }
}

template <typename T>
void SingleRangeAtomicOnSharedMem(T* data, int offset, int n)
{
  if (n <= 0) return;
  const unsigned int blockDim_x = 256;
  const unsigned int gridDim_x = n < 256 ? 1u : n / 256;
  for (unsigned int blockIdx_x = 0; blockIdx_x < gridDim_x; ++blockIdx_x) {
    T smem_data[BLOCK_SIZE] = {};
    for (unsigned int threadIdx_x = 0; threadIdx_x < blockDim_x; ++threadIdx_x) {
    
      unsigned int tid = (blockIdx_x * blockDim_x) + threadIdx_x;
      for ( unsigned int i = tid; i < n; i += blockDim_x*gridDim_x){
        *(smem_data + offset) += (T)1;
      }
      if (blockIdx_x == gridDim_x && threadIdx_x == 0)
        data[threadIdx_x] = smem_data[threadIdx_x];
    }
    for (unsigned int slot=0; slot<256; ++slot)
      source_sample(5, blockIdx_x, slot, (long double)smem_data[slot]);
  }
}

}
#endif
