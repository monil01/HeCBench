#ifndef PARTICLEFILTER_INDEPENDENT_REFERENCE_H
#define PARTICLEFILTER_INDEPENDENT_REFERENCE_H
#include <vector>
#include <cmath>
#include <algorithm>

// Independent signed-wrap oracle: wide product, quotient/remainder interpretation,
// rather than production unsigned32 arithmetic. FP32 source math stays FP32.
static int reference_step(int state) {
  long long wide=1103515245LL*state+12345;
  long long bits=wide%4294967296LL;
  if (bits<0) bits+=4294967296LL;
  if (bits>=2147483648LL) bits-=4294967296LL;
  return int(bits%2147483647LL);
}
static float reference_uniform(int &state) {
  state=reference_step(state);
  return std::fabs(state/(float)2147483647);
}
static float reference_host_normal(int &state) {
  float u=reference_uniform(state),v=reference_uniform(state);
  float cosine=cos(2*PI*v);
  float rt=-2*log(u);
  return sqrt(rt)*cosine;
}
static float reference_kernel_normal(int &state) {
  float p=reference_uniform(state),q=reference_uniform(state);
  return sqrtf(-2.0f*logf(p))*cosf(2.0f*PI*q);
}
static std::vector<unsigned char> reference_video(int width,int height,int frames,int &state) {
  int size=width*height*frames;
  std::vector<unsigned char> points(size),video(size,100);
  long long initial=(long long)(height/2)*height*frames+(width/2)*frames;
  points[initial>=size?0:initial]=1;
  for (int frame=1;frame<frames;++frame) {
    long long col=std::abs(height/2+frame-1),row=std::abs(width/2-2*(frame-1));
    long long index=row*height*frames+col*frames+frame;
    points[index>=size?0:index]=1;
  }
  // Integer squared-distance stencil rather than source sqrt/pow dilation.
  for (int point=0;point<size;++point) if (points[point]) {
    int frame=point%frames,col=(point/frames)%height,row=point/(frames*height);
    for (int dx=-4;dx<=4;++dx) for (int dy=-4;dy<=4;++dy) {
      int x=row+dx,y=col+dy;
      if (dx*dx+dy*dy<25 && x>=0 && x<width && y>=0 && y<height)
        video[(x*height+y)*frames+frame]=228;
    }
  }
  for (int i=0;i<size;++i) {
    int noise=(int)(5*reference_host_normal(state));
    video[i]=(unsigned char)((int(video[i])+noise)&255);
  }
  return video;
}
struct ReferenceState {
  int n,width,height,frames,count;
  std::vector<int> seeds,offsets,indices;
  std::vector<float> px,py,x,y,likelihood,weights,partial,cdf,thresholds;
};
static ReferenceState reference_state(int width,int height,int frames,int n,const int *seeds) {
  ReferenceState r;
  r.n=n;r.width=width;r.height=height;r.frames=frames;
  for (int dx=-4;dx<=4;++dx) for (int dy=-4;dy<=4;++dy)
    if (dx*dx+dy*dy<25) {r.offsets.push_back(dy);r.offsets.push_back(dx);}
  r.count=r.offsets.size()/2;
  r.seeds.assign(seeds,seeds+n);r.px.assign(n,float(height/2));r.py.assign(n,float(width/2));
  r.x.resize(n);r.y.resize(n);r.likelihood.resize(n);r.weights.resize(n);
  r.indices.resize(n*r.count);r.partial.resize((n+BLOCK_SIZE-1)/BLOCK_SIZE);
  r.cdf.resize(n);r.thresholds.resize(n);
  return r;
}
// Independent even/odd recursive fold equals source halving-stride tree, not
// a different sequential sum. Source FP32 addition grouping is mandatory.
static float reference_reduce(const std::vector<float> &weights,int n,int base,int step,int count) {
  if (count==1) return base<n?weights[base]:0.f;
  float left=reference_reduce(weights,n,base,step*2,count/2);
  float right=reference_reduce(weights,n,base+step,step*2,count/2);
  return left+right;
}
static void reference_likelihood(ReferenceState &r,const unsigned char *video,int frame) {
  for (int i=0;i<r.n;++i) {
    float nx=reference_kernel_normal(r.seeds[i]),ny=reference_kernel_normal(r.seeds[i]);
    r.x[i]=r.px[i]+(1.0f+5.0f*nx);
    r.y[i]=r.py[i]+(-2.0f+2.0f*ny);
    float sum=0;
    for (int q=0;q<r.count;++q) {
      long long x=int(r.x[i])+r.offsets[2*q+1],y=int(r.y[i])+r.offsets[2*q];
      long long address=std::llabs((x*r.height+y)*r.frames+frame);
      if (address>=r.width*r.height*r.frames) address=0;
      r.indices[i*r.count+q]=(int)address;
      int pixel=video[address];
      // Algebraically independent difference-of-squares, integer EXACT before
      // the same source FP32 division/addition order.
      sum+=(256*pixel-41984)/50.0f;
    }
    r.likelihood[i]=sum/r.count-300.0f;
  }
  // Independently choose the largest completed log likelihood. Dividing out
  // this common exponential factor leaves the declared categorical law intact.
  float largest=*std::max_element(r.likelihood.begin(),r.likelihood.end());
  for (int i=0;i<r.n;++i)
    r.weights[i]=(1.0f/float(r.n))*expf(r.likelihood[i]-largest);
  for (int block=0;block<int(r.partial.size());++block)
    r.partial[block]=reference_reduce(r.weights,r.n,block*BLOCK_SIZE,1,BLOCK_SIZE);
}
static void reference_normalize(ReferenceState &r) {
  float sum=0;
  for (float term:r.partial) sum+=term;
  r.partial[0]=sum;
  float prefix=0;
  for (int i=0;i<r.n;++i) {
    r.weights[i]/=sum;
    prefix=r.weights[i]+prefix;
    r.cdf[i]=prefix;
  }
  float normal=reference_kernel_normal(r.seeds[0]);
  float offset=(1.0f/float(r.n))*normal;
  for (int i=0;i<r.n;++i) r.thresholds[i]=offset+i/float(r.n);
}
static int reference_index(const float *cdf,int n,float value) {
  // Independent expected lookup ONLY. Production remains naive FROM-ZERO scan.
  int low=0,high=n;
  while (low<high) {int middle=low+(high-low)/2;if (cdf[middle]>=value) high=middle;else low=middle+1;}
  return low==n?n-1:low;
}
static void reference_resample(ReferenceState &r) {
  for (int i=0;i<r.n;++i) {
    int index=reference_index(r.cdf.data(),r.n,r.thresholds[i]);
    r.px[i]=r.x[index];r.py[i]=r.y[index];
  }
}
#endif
