#include "rotate.hpp"
Work work;
// Literal original ring-cycle kernel, scalar CUDA block/lane mapping.
void rotate_kernel(float* matrix,const int n){
  ++work.calls;
  int teams=(n/2+255)/256;
  for(int block=0;block<teams;++block){++work.teams;
    for(int lane=0;lane<256;++lane){++work.lanes;
      int layer=block*256+lane;
      if(layer<n/2){++work.layers;
        int first=layer;
        int last=n-1-layer;
        for(int i=first;i<last;++i){
          int offset=i-first;
          float top=matrix[first*n+i];
          matrix[first*n+i]=matrix[(last-offset)*n+first];
          matrix[(last-offset)*n+first]=matrix[last*n+(last-offset)];
          matrix[last*n+(last-offset)]=matrix[i*n+last];
          matrix[i*n+last]=top;
          ++work.cycles;work.reads+=4;work.writes+=4;
        }
      }
    }
  }
}
