#include "axpby.h"
#include <cmath>
// Fixed actual source instantiation: depth3 / float tensors. Source metadata
// capacities48tensors/320blocks, flush/carry and BOTH ILP4 paths retained.
// Scalar packet copies replace device aligned_storage aliasing, not SIMD.
struct Metadata {Tensor *entries[48];int64_t sizes[48];unsigned char tensor[320];int chunk[320];int start_tensor;};
static bool aligned(const float *p){return reinterpret_cast<uintptr_t>(p)%16==0;}
static void launch(const Metadata &m,int blocks,int chunk_size,float a,float b,int arg,int &noop,Work &work){
  ++work.launches;
  for(int block=0;block<blocks;block++){
    ++work.blocks;
    int tensor=m.tensor[block],chunk=m.chunk[block];
    const Tensor &t=*m.entries[tensor];
    int64_t offset=int64_t(chunk)*chunk_size;
    const float *x=t.x+offset,*y=t.y+offset;float *out=t.out+offset;
    int n=int(m.sizes[tensor]-offset);
    bool packet=n%4==0&&chunk_size%4==0&&aligned(x)&&aligned(y)&&aligned(out);
    for(int lane=0;lane<512;lane++){
      ++work.lanes;bool finite=true;
      float rx[4],ry[4],ro[4];
      if(packet){
        for(int first=lane;first*4<n&&first*4<chunk_size;first+=512){
          ++work.packets;
          for(int ii=0;ii<4;ii++){rx[ii]=x[first*4+ii];ry[ii]=y[first*4+ii];}
          for(int ii=0;ii<4;ii++){
            ro[ii]=a*rx[ii]+b*ry[ii];++work.arithmetic;
            if(arg==-1)finite=finite&&(std::isfinite(rx[ii])&&std::isfinite(ry[ii]));
            if(arg==0)finite=finite&&std::isfinite(rx[ii]);
            if(arg==1)finite=finite&&std::isfinite(ry[ii]);
          }
          for(int ii=0;ii<4;ii++){out[first*4+ii]=ro[ii];++work.valid;}
        }
      }else{
        for(int first=0;first<n&&first<chunk_size;first+=512*4){
          ++work.packets;
          for(int ii=0;ii<4;ii++){
            rx[ii]=0;ry[ii]=0;int i=first+lane+ii*512;
            if(i<n&&i<chunk_size){rx[ii]=x[i];ry[ii]=y[i];}
          }
          for(int ii=0;ii<4;ii++){
            ro[ii]=a*rx[ii]+b*ry[ii];++work.arithmetic;
            if(arg==-1)finite=finite&&(std::isfinite(rx[ii])&&std::isfinite(ry[ii]));
            if(arg==0)finite=finite&&std::isfinite(rx[ii]);
            if(arg==1)finite=finite&&std::isfinite(ry[ii]);
          }
          for(int ii=0;ii<4;ii++){
            int i=first+lane+ii*512;
            if(i<n&&i<chunk_size){out[i]=ro[ii];++work.valid;}
          }
        }
      }
      if(!finite)noop=1; // Source diagnostic is sticky, never gates computation.
    }
  }
}
Work axpby_kernel(Tensor *tensors,int ntensors,int chunk_size,float a,float b,int arg,int &noop){
  Work work{};Metadata m{};m.start_tensor=0;int block_info=0,tensor_info=0;
  for(int t=0;t<ntensors;t++){
    m.entries[tensor_info]=tensors+t;m.sizes[tensor_info]=tensors[t].length;++tensor_info;
    int64_t chunks=(tensors[t].length+chunk_size-1)/chunk_size;
    for(int chunk=0;chunk<chunks;chunk++){
      m.tensor[block_info]=static_cast<unsigned char>(tensor_info-1);m.chunk[block_info]=chunk;++block_info;
      bool tensors_full=tensor_info==48&&chunk==chunks-1;
      bool blocks_full=block_info==320;
      bool last=t==ntensors-1&&chunk==chunks-1;
      if(tensors_full||blocks_full||last){
        launch(m,block_info,chunk_size,a,b,arg,noop,work);block_info=0;
        if(chunk==chunks-1){tensor_info=0;m.start_tensor=t+1;}
        else{m.sizes[0]=m.sizes[tensor_info-1];m.entries[0]=m.entries[tensor_info-1];tensor_info=1;m.start_tensor=t;}
      }
    }
  }
  return work;
}
