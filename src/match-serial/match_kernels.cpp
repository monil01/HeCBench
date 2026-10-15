// Serial phase lowering of each original OMP shared-memory matching variant.
// Every repeat is driven by main; no dot-product/repeat cache is used.
#include "match_kernels.h"
void Match1(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int p1=0;p1<npts;++p1) {
    float max_score=0.0f;int index=-1;
    for(int p2=0;p2<npts;++p2) {
      float score=0.0f;
      for(int d=0;d<NDIM;++d)score+=d_pts1[p1*NDIM+d]*d_pts2[p2*NDIM+d];
      if(score>max_score){max_score=score;index=p2;}
    }
    d_score[p1]=max_score;d_index[p1]=index;
  }
}

void Match2(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M2W) {

      float buffer1[M2W*NDIM];  
      float buffer2[M2H*NDIM];  
      float scores[M2W*M2H];    
      
    float lane_max[256] = {}; int lane_index[256];
    for(int lane=0;lane<256;++lane)lane_index[lane]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];
        if (ty<M2W)
          for (int d=tx;d<NDIM;d+=M2W)
            for (int j=ty;j<M2W;j+=M2H)
              buffer1[j*NDIM + d] = d_pts1[(bp1 + j)*NDIM + d];   
        
        
        
    }
    for(int bp2=0;bp2<npts;bp2+=M2H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          for (int d=tx;d<NDIM;d+=M2W)
            buffer2[ty*NDIM + d] = d_pts2[(bp2 + ty)*NDIM + d]; 
          
    }
    // Phase: compute dots; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


          float score = 0.0f;
          for (int d=0;d<NDIM;d++) 
            score += buffer1[tx*NDIM + d]*buffer2[ty*NDIM + d];   
          scores[idx] = score;
          
    }
    // Phase: reduce candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          
          if (ty==0) {
            for (int i=0;i<M2H;i++) {
              if (scores[i*M2W + tx]>max_score) {
                max_score = scores[i*M2W + tx];
                index = bp2 + i;
              }
            }
          }
          
    }
    }
    // Phase: store all first-point outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

        
        if (ty==0) {
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match3(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M2W) {

      float buffer1[M2W*(NDIM + 1)]; 
      float buffer2[M2H*NDIM];
      float scores[M2W*M2H];
      
    float lane_max[256] = {}; int lane_index[256];
    for(int lane=0;lane<256;++lane)lane_index[lane]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];
        if (ty<M2W)
          for (int d=tx;d<NDIM;d+=M2W)
            for (int j=ty;j<M2W;j+=M2H)
              buffer1[j*(NDIM + 1) + d] = d_pts1[(bp1 + j)*NDIM + d]; 
        
        
        
    }
    for(int bp2=0;bp2<npts;bp2+=M2H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          for (int d=tx;d<NDIM;d+=M2W)
            buffer2[ty*NDIM + d] = d_pts2[(bp2 + ty)*NDIM + d];
          
    }
    // Phase: compute dots; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


          float score = 0.0f;
          for (int d=0;d<NDIM;d++) 
            score += buffer1[tx*(NDIM + 1) + d]*buffer2[ty*NDIM + d]; 
          scores[idx] = score;
          
    }
    // Phase: reduce candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          
          if (ty==0) {
            for (int i=0;i<M2H;i++) {
              if (scores[i*M2W + tx]>max_score) {
                max_score = scores[i*M2W + tx];
                index = bp2 + i;
              }
            }
          }
          
    }
    }
    // Phase: store all first-point outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

  
        if (ty==0) {
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match4(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M2W) {

      float4 buffer1[M2W*(NDIM/4 + 1)];  
      float4 buffer2[M2H*NDIM/4];        
      float scores[M2W*M2H];
      
    float lane_max[256] = {}; int lane_index[256];
    for(int lane=0;lane<256;++lane)lane_index[lane]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];
        if (ty<M2W)
          for (int d=tx;d<NDIM/4;d+=M2W)
            for (int j=ty;j<M2W;j+=M2H)
              buffer1[j*(NDIM/4 + 1) + d] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d); 
        
        
        
    }
    for(int bp2=0;bp2<npts;bp2+=M2H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          for (int d=tx;d<NDIM/4;d+=M2W)
            buffer2[ty*NDIM/4 + d] = match_load4(d_pts2, (bp2 + ty)*(NDIM/4) + d); 
          
    }
    // Phase: compute dots; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


          float score = 0.0f;
          for (int d=0;d<NDIM/4;d++) {
            float4 v1 = buffer1[tx*(NDIM/4 + 1) + d]; 
            float4 v2 = buffer2[ty*(NDIM/4) + d];     
            score += v1.x*v2.x; score += v1.y*v2.y;
            score += v1.z*v2.z; score += v1.w*v2.w;
          }
          scores[idx] = score;
          
    }
    // Phase: reduce candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          
          if (ty==0) {
            for (int i=0;i<M2H;i++) {
              if (scores[i*M2W + tx]>max_score) {
                max_score = scores[i*M2W + tx];
                index = bp2 + i;
              }
            }
          }
          
    }
    }
    // Phase: store all first-point outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M2W,ty=lane/M2W;
      int idx=ty*M2W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

        
        if (ty==0) {
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match5(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M5W) {

      float4 buffer1[M5W*(NDIM/4 + 1)]; 
      float4 buffer2[M5H*NDIM/4];       
      float scores[M5W*M5H];
      
    float lane_max[256] = {}; int lane_index[256];
    for(int lane=0;lane<256;++lane)lane_index[lane]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];
        if (ty<M5W)
          for (int d=tx;d<NDIM/4;d+=M5W)
            for (int j=ty;j<M5W;j+=M5H)
              buffer1[j*(NDIM/4 + 1) + d] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d);
        
        
        
    }
    for(int bp2=0;bp2<npts;bp2+=M5H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          for (int d=tx;d<NDIM/4;d+=M5W)
            buffer2[ty*NDIM/4 + d] = match_load4(d_pts2, (bp2 + ty)*(NDIM/4) + d);
          
    }
    // Phase: compute dots; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


          if (ty<M5H/M5R) {  
            float score[M5R];                                    
            for (int dy=0;dy<M5R;dy++)
              score[dy] = 0.0f;
            for (int d=0;d<NDIM/4;d++) {
              float4 v1 = buffer1[tx*(NDIM/4 + 1) + d];
              for (int dy=0;dy<M5R;dy++) {
                float4 v2 = buffer2[(M5R*ty + dy)*(NDIM/4) + d];    
                score[dy] += v1.x*v2.x; score[dy] += v1.y*v2.y;
                score[dy] += v1.z*v2.z; score[dy] += v1.w*v2.w;
              }
            }
            for (int dy=0;dy<M5R;dy++)
              scores[tx + M5W*(M5R*ty + dy)] = score[dy];
          }
          
    }
    // Phase: reduce candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          
          if (ty==0) {
            for (int i=0;i<M5H;i++) {
              if (scores[i*M2W + tx]>max_score) {
                max_score = scores[i*M5W + tx];
                index = bp2 + i;
              }
            }
          }
          
    }
    }
    // Phase: store all first-point outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


        if (ty==0) {
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match6(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M5W) {

      float4 buffer1[M5W*(NDIM/4 + 1)]; 
      float4 buffer2[M5H*NDIM/4];       
      
    float lane_max[256] = {}; int lane_index[256];
    for(int lane=0;lane<256;++lane)lane_index[lane]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];
        if (ty<M5W)
          for (int d=tx;d<NDIM/4;d+=M5W)
            for (int j=ty;j<M5W;j+=M5H)
              buffer1[j*(NDIM/4 + 1) + d] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d);
        
        
    }
    for(int bp2=0;bp2<npts;bp2+=M5H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          for (int d=tx;d<NDIM/4;d+=M5W)
            buffer2[ty*NDIM/4 + d] = match_load4(d_pts2, (bp2 + ty)*(NDIM/4) + d);
          
    }
    // Phase: compute dots and lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


          if (ty<M5H/M5R) {  
            float score[M5R];                                    
            for (int dy=0;dy<M5R;dy++)
              score[dy] = 0.0f;
            for (int d=0;d<NDIM/4;d++) {
              float4 v1 = buffer1[tx*(NDIM/4 + 1) + d];
              for (int dy=0;dy<M5R;dy++) {
                float4 v2 = buffer2[(M5R*ty + dy)*(NDIM/4) + d];    
                score[dy] += v1.x*v2.x; score[dy] += v1.y*v2.y;
                score[dy] += v1.z*v2.z; score[dy] += v1.w*v2.w;
              }
            }
            for (int dy=0;dy<M5R;dy++) {
              if (score[dy]>max_score) {   
                max_score = score[dy];     
                index = bp2 + M5R*ty + dy;               
              }
            }
          }
          
    }
    }
    // Typed shared reduction arrays replace source float/int alias overlay.
    float scores[M5W*M5H/M5R];int indices[M5W*M5H/M5R];
    // Phase: publish lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

        if (ty<M5H/M5R) {
          scores[ty*M5W + tx] = max_score;  
          indices[ty*M5W + tx] = index;     
        }
        
    }
    // Phase: reduce lane partitions and store all outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M5W,ty=lane/M5W;
      int idx=ty*M5W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

        
        if (ty==0) {
          max_score = scores[tx];
          index = indices[tx];
          for (int y=0;y<M5H/M5R;y++)
            if (scores[y*M5W + tx]>max_score) {
              max_score = scores[y*M5W + tx]; 
              index = indices[y*M5W + tx];    
            }
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match7(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M7W) {

      float4 buffer1[M7W*NDIM/4]; 
      float4 buffer2[M7H*NDIM/4];       
      
    float lane_max[256] = {}; int lane_index[256];
    for(int lane=0;lane<256;++lane)lane_index[lane]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];
        for (int d=tx;d<NDIM/4;d+=M7W)
          for (int j=ty;j<M7W;j+=M7H/M7R)      
            buffer1[j*NDIM/4 + (d + j)%(NDIM/4)] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d);
        
        
    }
    for(int bp2=0;bp2<npts;bp2+=M7H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

          for (int d=tx;d<NDIM/4;d+=M7W)
            for (int j=ty;j<M7H;j+=M7H/M7R)       
              buffer2[j*NDIM/4 + d] = match_load4(d_pts2, (bp2 + j)*(NDIM/4) + d);
          
    }
    // Phase: compute dots and lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];


          float score[M7R];                                    
          for (int dy=0;dy<M7R;dy++)
            score[dy] = 0.0f;
          for (int d=0;d<NDIM/4;d++) {
            float4 v1 = buffer1[tx*NDIM/4 + (d + tx)%(NDIM/4)];
            for (int dy=0;dy<M7R;dy++) {
              float4 v2 = buffer2[(M7R*ty + dy)*(NDIM/4) + d];    
              score[dy] += v1.x*v2.x;
              score[dy] += v1.y*v2.y;
              score[dy] += v1.z*v2.z;
              score[dy] += v1.w*v2.w;
            }
          }
          for (int dy=0;dy<M7R;dy++) {
            if (score[dy]>max_score) {   
              max_score = score[dy];     
              index = bp2 + M7R*ty + dy;               
            }
          }
          
    }
    }
    // Typed shared reduction arrays replace source float/int alias overlay.
    float scores[M7W*M7H/M7R];int indices[M7W*M7H/M7R];
    // Phase: publish lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

        scores[ty*M7W + tx] = max_score;  
        indices[ty*M7W + tx] = index;     
        
    }
    // Phase: reduce lane partitions and store all outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      float &max_score=lane_max[lane];int &index=lane_index[lane];

        
        if (ty==0) {
          max_score = scores[tx];
          index = indices[tx];
          for (int y=0;y<M7H/M7R;y++)
            if (scores[y*M7W + tx]>max_score) {
              max_score = scores[y*M7W + tx]; 
              index = indices[y*M7W + tx];    
            }
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match8(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M7W) {

      float4 buffer1[M7W*NDIM/4]; 
      float4 buffer2[M7H*NDIM/4];       
      
    float lane_max[256][NRX] = {}; int lane_index[256][NRX];
    for(int lane=0;lane<256;++lane)for(int k=0;k<NRX;++k)lane_index[lane][k]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
        for (int d=tx;d<NDIM/4;d+=M7W)
          for (int j=ty;j<M7W;j+=M7H/M7R)     
            buffer1[j*NDIM/4 + (d + j)%(NDIM/4)] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d);

        
    }
    for(int bp2=0;bp2<npts;bp2+=M7H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

          for (int d=tx;d<NDIM/4;d+=M7W)
            for (int j=ty;j<M7H;j+=M7H/M7R)       
              buffer2[j*NDIM/4 + d] = match_load4(d_pts2, (bp2 + j)*(NDIM/4) + d);
          
    }
    // Phase: compute dots and lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];


          if (idx<M7W*M7H/M7R/NRX) {
            float score[M7R][NRX];                                    
            for (int dy=0;dy<M7R;dy++)
              for (int i=0;i<NRX;i++)
                score[dy][i] = 0.0f;
            for (int d=0;d<NDIM/4;d++) {
              float4 v1[NRX];
              for (int i=0;i<NRX;i++) 
                v1[i] = buffer1[((M7W/NRX)*i + ix)*NDIM/4 + (d + (M7W/NRX)*i + ix)%(NDIM/4)];
              for (int dy=0;dy<M7R;dy++) {
                float4 v2 = buffer2[(M7R*iy + dy)*(NDIM/4) + d];    
                for (int i=0;i<NRX;i++) {
                  score[dy][i] += v1[i].x*v2.x;
                  score[dy][i] += v1[i].y*v2.y;
                  score[dy][i] += v1[i].z*v2.z;
                  score[dy][i] += v1[i].w*v2.w;
                }
              }
            }
            for (int dy=0;dy<M7R;dy++) {
              for (int i=0;i<NRX;i++) {
                if (score[dy][i]>max_score[i]) {
                  max_score[i] = score[dy][i];     
                  index[i] = bp2 + M7R*iy + dy;
                }
              }
            }
          }
          
    }
    }
    // Typed shared reduction arrays replace source float/int alias overlay.
    float scores[M7W*M7H/M7R];int indices[M7W*M7H/M7R];
    // Phase: publish lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

        if (idx<M7W*M7H/M7R/NRX) {
          for (int i=0;i<NRX;i++) {
            scores[iy*M7W + (M7W/NRX)*i + ix] = max_score[i];  
            indices[iy*M7W + (M7W/NRX)*i + ix] = index[i];
          }
        }
        
    }
    // Phase: reduce lane partitions and store all outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

        
        if (ty==0) {
          float max_score = scores[tx];
          int index = indices[tx];
          for (int y=0;y<M7H/M7R;y++)
            if (scores[y*M7W + tx]>max_score) {
              max_score = scores[y*M7W + tx]; 
              index = indices[y*M7W + tx];    
            }
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match9(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M7W) {

      float4 buffer1[M7W*NDIM/4]; 
      float4 buffer2[M7H*NDIM/4];       
      
    float lane_max[128][NRX] = {}; int lane_index[128][NRX];
    for(int lane=0;lane<128;++lane)for(int k=0;k<NRX;++k)lane_index[lane][k]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<128;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
        for (int d=tx;d<NDIM/4;d+=M7W)
          for (int j=ty;j<M7W;j+=M7H/M7R/NRX)     
            buffer1[j*NDIM/4 + (d + j)%(NDIM/4)] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d);

        
    }
    for(int bp2=0;bp2<npts;bp2+=M7H) {
    // Phase: load candidate tile; all logical lanes complete before next phase.
    for(int lane=0;lane<128;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

          for (int d=tx;d<NDIM/4;d+=M7W)
            for (int j=ty;j<M7H;j+=M7H/M7R/NRX)       
              buffer2[j*NDIM/4 + d] = match_load4(d_pts2, (bp2 + j)*(NDIM/4) + d);
          
    }
    // Phase: compute dots and lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<128;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];


          float score[M7R][NRX];                                    
          for (int dy=0;dy<M7R;dy++)
            for (int i=0;i<NRX;i++)
              score[dy][i] = 0.0f;
          for (int d=0;d<NDIM/4;d++) {
            float4 v1[NRX];
            for (int i=0;i<NRX;i++) 
              v1[i] = buffer1[((M7W/NRX)*i + ix)*NDIM/4 + (d + (M7W/NRX)*i + ix)%(NDIM/4)];
            for (int dy=0;dy<M7R;dy++) {
              float4 v2 = buffer2[(M7R*iy + dy)*(NDIM/4) + d];    
              for (int i=0;i<NRX;i++) {
                score[dy][i] += v1[i].x*v2.x;
                score[dy][i] += v1[i].y*v2.y;
                score[dy][i] += v1[i].z*v2.z;
                score[dy][i] += v1[i].w*v2.w;
              }
            }
          }
          for (int dy=0;dy<M7R;dy++) {
            for (int i=0;i<NRX;i++) {
              if (score[dy][i]>max_score[i]) {
                max_score[i] = score[dy][i];     
                index[i] = bp2 + M7R*iy + dy;
              }
            }
          }
          
    }
    }
    // Typed shared reduction arrays replace source float/int alias overlay.
    float scores[M7W*M7H/M7R];int indices[M7W*M7H/M7R];
    // Phase: publish lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<128;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

        if (idx<M7W*M7H/M7R/NRX) {
          for (int i=0;i<NRX;i++) {
            scores[iy*M7W + (M7W/NRX)*i + ix] = max_score[i];  
            indices[iy*M7W + (M7W/NRX)*i + ix] = index[i];
          }
        }
        
    }
    // Phase: reduce lane partitions and store all outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<128;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

        
        if (ty==0) {
          float max_score = scores[tx];
          int index = indices[tx];
          for (int y=0;y<M7H/M7R;y++)
            if (scores[y*M7W + tx]>max_score) {
              max_score = scores[y*M7W + tx]; 
              index = indices[y*M7W + tx];    
            }
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}

void Match10(const float *d_pts1,const float *d_pts2,float *d_score,int *d_index,int npts) {
  for(int bp1=0;bp1<npts;bp1+=M7W) {

      float4 buffer1[M7W*NDIM/4];    // 32*32
      float4 buffer2[M7H*NUM];       // 32*8
      
    float lane_max[256][NRX] = {}; int lane_index[256][NRX];
    for(int lane=0;lane<256;++lane)for(int k=0;k<NRX;++k)lane_index[lane][k]=-1;
    // Phase: load first point tile; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
        for (int d=tx;d<NDIM/4;d+=M7W)
          for (int j=ty;j<M7W;j+=M7H/M7R)     
            buffer1[j*NDIM/4 + (d + j)%(NDIM/4)] = match_load4(d_pts1, (bp1 + j)*(NDIM/4) + d);

        
    }
    float lane_scores[256][M7R][NRX]; float4 lane_temp[256];
    for(int bp2=0;bp2<npts;bp2+=M7H) {
    // Phase: initialize tile scores and candidate pipeline; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
float (&score)[M7R][NRX]=lane_scores[lane];
      int d=idx%NUM,j=idx/NUM;

                                              
          for (int dy=0;dy<M7R;dy++)
            for (int i=0;i<NRX;i++)
              score[dy][i] = 0.0f;

          
          
          buffer2[j*NUM + d] = match_load4(d_pts2, (bp2 + j)*(NDIM/4) + d);
          
          
    }
    for(int dp=0;dp<NDIM/4;dp+=NUM) {
    // Phase: prefetch next segment and compute current segment; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
float (&score)[M7R][NRX]=lane_scores[lane];
      int d=idx%NUM,j=idx/NUM;
float4 &temp=lane_temp[lane];

            
            if (dp<(NDIM/4-NUM))
              temp = match_load4(d_pts2, (bp2 + j)*(NDIM/4) + dp + d + NUM);

            if (idx<M7W*M7H/M7R/NRX) {
              for (int d=0;d<NUM;d++) {
                float4 v1[NRX];
                for (int i=0;i<NRX;i++) 
                  v1[i] = buffer1[(((M7W/NRX)*i + ix)<<5) + ((dp + d + (M7W/NRX)*i + ix)&31)];
                //v1[i] = buffer1[((M7W/NRX)*i + ix)*NDIM/4 + (dp + d + (M7W/NRX)*i + ix)%(NDIM/4)];
                for (int dy=0;dy<M7R;dy++) {
                  float4 v2 = buffer2[(M7R*iy + dy)*NUM + d];    
                  for (int i=0;i<NRX;i++) {
                    score[dy][i] += v1[i].x*v2.x;
                    score[dy][i] += v1[i].y*v2.y;
                    score[dy][i] += v1[i].z*v2.z;
                    score[dy][i] += v1[i].w*v2.w;
                  }
                }
              }
            }
            
    }
    // Phase: commit next pipeline segment after all reads; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
float (&score)[M7R][NRX]=lane_scores[lane];
      int d=idx%NUM,j=idx/NUM;
float4 &temp=lane_temp[lane];


            if (dp<(NDIM/4-NUM)) {
              buffer2[j*NUM + d] = temp;
              
            }
          
    }
    }
    // Phase: update lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];
float (&score)[M7R][NRX]=lane_scores[lane];
      int d=idx%NUM,j=idx/NUM;

          for (int dy=0;dy<M7R;dy++) {
            for (int i=0;i<NRX;i++) {
              if (score[dy][i]>max_score[i]) {
                max_score[i] = score[dy][i];     
                index[i] = bp2 + M7R*iy + dy;
              }
            }
          }
          
        
    }
    }
    // Typed shared reduction arrays replace source float/int alias overlay.
    float scores[M7W*M7H/M7R];int indices[M7W*M7H/M7R];
    // Phase: publish lane maxima; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

        if (idx<M7W*M7H/M7R/NRX) {
          for (int i=0;i<NRX;i++) {
            scores[iy*M7W + (M7W/NRX)*i + ix] = max_score[i];  
            indices[iy*M7W + (M7W/NRX)*i + ix] = index[i];
          }
        }
        
    }
    // Phase: reduce lane partitions and store all outputs; all logical lanes complete before next phase.
    for(int lane=0;lane<256;++lane) {
      int tx=lane%M7W,ty=lane/M7W;
      int idx=ty*M7W+tx;
      int ix=idx/(1)%(M7W/NRX),iy=idx/(M7W/NRX);
      float (&max_score)[NRX]=lane_max[lane];int (&index)[NRX]=lane_index[lane];

        
        if (ty==0) {
          float max_score = scores[tx];
          int index = indices[tx];
          for (int y=0;y<M7H/M7R;y++)
            if (scores[y*M7W + tx]>max_score) {
              max_score = scores[y*M7W + tx]; 
              index = indices[y*M7W + tx];    
            }
          d_score[bp1 + tx] = max_score;
          d_index[bp1 + tx] = index;
        }
      
    }
  }
}
