// NVIDIA2019 Apache-2.0 source-derived CPU oracle; see LICENSE.source.
// Does NOT link/call production. Scan history evaluates the source 16-lane DAG;
// intersections independently use the original inactive binary-search kernel.
#include "pipeline.h"
void source_cpu(const Graph& g,bool weighted,float* fill,float* work,float* wi,float* ws,float* out) {
  for(int j=0;j<g.e;++j){fill[j]=weighted?float(j+1)/g.e:1.f;wi[j]=0.f;}
  for(int row=0;row<g.n;++row) {
    int length=g.ptr[row+1]-g.ptr[row];
    if(!weighted){work[row]=float(length);continue;}
    float carry=0;
    for(int chunk=0;chunk<(length+15)/16;++chunk) {
      float history[5][16];
      for(int lane=0;lane<16;++lane) {
        int at=chunk*16+lane;
        history[0][lane]=at<length?fill[g.ind[g.ptr[row]+at]]:0.f;
      }
      for(int level=1;level<=4;++level)for(int lane=0;lane<16;++lane) {
        history[level][lane]=history[level-1][lane];
        if(lane>=(1<<(level-1)))history[level][lane]+=history[level-1][lane-(1<<(level-1))];
      }
      carry=history[4][15]+carry;
    }
    work[row]=carry;
  }
  for(int row=0;row<g.n;++row)for(int j=g.ptr[row];j<g.ptr[row+1];++j) {
    int col=g.ind[j];ws[j]=work[row]+work[col];
    int Ni=g.ptr[row+1]-g.ptr[row],Nj=g.ptr[col+1]-g.ptr[col];
    int ref=(Ni<Nj)?row:col,cur=(Ni<Nj)?col:row;
    for(int i=g.ptr[ref];i<g.ptr[ref+1];++i) {
      int key=g.ind[i],left=g.ptr[cur],right=g.ptr[cur+1]-1,match=-1;
      while(left<=right) {
        int middle=(left+right)>>1;
        if(g.ind[middle]>key)right=middle-1;
        else if(g.ind[middle]<key)left=middle+1;
        else {match=middle;break;}
      }
      if(match!=-1)wi[j]+=weighted?fill[key]:float(1.0);
    }
    float Wi=wi[j],Ws=ws[j];
    out[j]=(float(0.46)*g.val[j])*(Wi/(Ws-Wi));
  }
}
