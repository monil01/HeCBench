#include "kernel.h"
namespace {KernelCalls calls={0,0};}
void reset_kernel_calls() {calls={0,0};}
KernelCalls kernel_calls() {return calls;}
template <typename T>
void threads_copy_kernel_base(const T *in,T *out,const size_t n) {
  for(size_t i=0;i<n;++i) out[i]=in[i];
  ++calls.base;
}
template <typename T,int vec_size>
void threads_copy_kernel(const T *in,T *out,const size_t n) {
  const int block_work_size=256*vec_size;
  const size_t blocks=(n+block_work_size-1)/block_work_size;
  for(size_t block=0;block<blocks;++block) for(size_t lane=0;lane<256;++lane) {
    const size_t index=block*block_work_size+lane*vec_size;
    // Approved P1: original CUDA omitted this and unsigned remaining wrapped.
    if(index>=n) continue;
    const size_t remaining=n-index;
    if(remaining<vec_size) {
      for(size_t i=index;i<n;++i) out[i]=in[i];
    } else {
      // Full packet LOAD, then STORE. No scalar-array reinterpret alias/lifetime
      // assumption and no read/store of nonexistent tail components.
      data_t<T,vec_size> packet;
      for(int component=0;component<vec_size;++component)
        packet.data[component]=in[index+component];
      for(int component=0;component<vec_size;++component)
        out[index+component]=packet.data[component];
    }
  }
  ++calls.packet;
}
#define PACKET(T,V) template void threads_copy_kernel<T,V>(const T*,T*,size_t);
#define TYPE(T) template void threads_copy_kernel_base<T>(const T*,T*,size_t); PACKET(T,1) PACKET(T,2) PACKET(T,4) PACKET(T,8) PACKET(T,16)
TYPE(int) TYPE(short) TYPE(char)
#undef TYPE
#undef PACKET
