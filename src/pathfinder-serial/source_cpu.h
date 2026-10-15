// Test-only manual scalar phase adapter of ORIGINAL pathfinder-cuda/main.cu.
// Distinct per-lane state objects retain private CUDA variables across barriers.
// Not an independent math oracle: independent padded row DP is in verify.cpp.
namespace source_cpu {
struct Lane {int xidx,W,E;bool isValid,computed;};
inline void launch(const int* wall,const int* src,int* dst,int* debug,
                   int iteration,int halo,int border,int cols,int t,int blocks) {
  for(int bx=0;bx<blocks;++bx) {
    int prev[250],result[250];
    Lane lanes[250];
    const int small_block_cols=250-iteration*halo*2;
    const int blkX=small_block_cols*bx-border,blkXmax=blkX+249;
    const int validXmin=blkX<0 ? -blkX:0;
    const int validXmax=blkXmax>cols-1 ? 249-(blkXmax-cols+1):249;
    for(int tx=0;tx<250;++tx) {
      Lane& lane=lanes[tx];
      lane.xidx=blkX+tx;lane.W=tx-1;lane.E=tx+1;
      lane.W=lane.W<validXmin?validXmin:lane.W;
      lane.E=lane.E>validXmax?validXmax:lane.E;
      lane.isValid=tx>=validXmin && tx<=validXmax;
      if(lane.xidx>=0 && lane.xidx<cols) prev[tx]=src[lane.xidx];
    }
    for(int i=0;i<iteration;++i) {
      for(int tx=0;tx<250;++tx) {
        Lane& lane=lanes[tx];lane.computed=false;
        if(tx>=i+1 && tx<=250-i-2 && lane.isValid) {
          lane.computed=true;
          int left=prev[lane.W],up=prev[tx],right=prev[lane.E];
          int shortest=left<=up?left:up;shortest=shortest<=right?shortest:right;
          int index=cols*(t+i)+lane.xidx;
          result[tx]=shortest+wall[index];
          if(tx==11 && i==0) debug[src[lane.xidx]]=1;
        }
      }
      if(i==iteration-1) break;
      for(int tx=0;tx<250;++tx) if(lanes[tx].computed) prev[tx]=result[tx];
    }
    for(int tx=0;tx<250;++tx) if(lanes[tx].computed) dst[lanes[tx].xidx]=result[tx];
  }
}
}
