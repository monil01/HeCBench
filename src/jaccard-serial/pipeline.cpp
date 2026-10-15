// Derived from NVIDIA2019 Apache-2.0 jaccard-cuda/main.cu; full notice in LICENSE.source.
#include "pipeline.h"
#include <algorithm>
unsigned long long stage_calls[4]={0,0,0,0};

void fill_stage(int e,float* w,bool weighted,float value) {
  ++stage_calls[0];
  int blocks=(e+255)/256;
  for(int b=0;b<blocks;++b)for(int lane=0;lane<256;++lane)
    for(int j=lane+b*256;j<e;j+=blocks*256)
      w[j]=weighted?float(j+1)/e:value;
}

static float prefix16(int n,const int* ind,const float* w) {
  float sum[16]={0},prior[16];
  int mn=((n+15)/16)*16;
  for(int base=0;base<mn;base+=16) {
    float last=sum[15];
    for(int lane=0;lane<16;++lane)sum[lane]=base+lane<n?w[ind[base+lane]]:0.0f;
    for(int offset=1;offset<16;offset*=2) {
      for(int lane=0;lane<16;++lane)prior[lane]=sum[lane];
      for(int lane=offset;lane<16;++lane)sum[lane]+=prior[lane-offset];
    }
    for(int lane=0;lane<16;++lane)sum[lane]+=last;
  }
  return sum[15];
}

void row_stage(const Graph& g,const float* w,float* work,bool weighted) {
  ++stage_calls[1];
  int blocks=(g.n+3)/4;
  for(int b=0;b<blocks;++b)for(int y=0;y<4;++y)
    for(int row=y+b*4;row<g.n;row+=blocks*4) {
      int start=g.ptr[row],length=g.ptr[row+1]-start;
      if(weighted)work[row]=prefix16(length,g.ind+start,w);
      else for(int x=0;x<16;++x)work[row]=float(length);
    }
}

void intersection_stage(const Graph& g,const float* v,const float* work,
                        float* weight_i,float* weight_s,bool weighted) {
  ++stage_calls[2];
  int blocks=(g.n+7)/8;
  for(int b=0;b<blocks;++b)for(int z=0;z<8;++z)
    for(int row=z+b*8;row<g.n;row+=blocks*8)
      for(int y=0;y<4;++y)
        for(int j=g.ptr[row]+y;j<g.ptr[row+1];j+=4)
          for(int x=0;x<8;++x) {
            int col=g.ind[j];
            int Ni=g.ptr[row+1]-g.ptr[row],Nj=g.ptr[col+1]-g.ptr[col];
            int ref=(Ni<Nj)?row:col,cur=(Ni<Nj)?col:row;
            weight_s[j]=work[row]+work[col];
            if(x==0) {
              float local_sum=0;
              int i_ptr=g.ptr[ref],j_ptr=g.ptr[cur];
              int ref_end=g.ptr[ref+1],cur_end=g.ptr[cur+1];
              while(i_ptr<ref_end&&j_ptr<cur_end) {
                int ref_col=g.ind[i_ptr],cur_col=g.ind[j_ptr];
                if(ref_col==cur_col) {
                  float ref_val=weighted?v[ref_col]:float(1.0);
                  local_sum+=ref_val;
                  ++i_ptr;++j_ptr;
                } else if(ref_col<cur_col)++i_ptr;
                else ++j_ptr;
              }
              if(local_sum!=0)weight_i[j]+=local_sum;
            }
          }
}

void final_stage(const Graph& g,const float* weight_i,const float* weight_s,float* weight_j) {
  ++stage_calls[3];
  const float gamma=float(0.46);
  int threads=std::min(g.e,256),blocks=(g.e+threads-1)/threads;
  for(int b=0;b<blocks;++b)for(int lane=0;lane<threads;++lane)
    for(int j=lane+b*threads;j<g.e;j+=blocks*threads) {
      float Wi=weight_i[j],Ws=weight_s[j];
      weight_j[j]=(gamma*g.val[j])*(Wi/(Ws-Wi));
    }
}
