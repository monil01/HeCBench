#define main benchmark_main
#include "main.cpp"
#undef main
#include <cstring>

int main(int argc,char **argv)
{
  using namespace mean_shift::gpu;
  if(argc!=2) return 1;
  auto source=utils::load_csv<N,D>(argv[1],',');
  std::vector<float> base(N*D),tiled(N*D),input(source.begin(),source.end());
  size_t checked=0;
  long double maximum=0;
  for(int fixture=0;fixture<4;++fixture) {
    if(fixture==1) for(int i=0;i<N;++i) for(int j=0;j<D;++j) input[i*D+j]=100.f*i;
    if(fixture==2) { std::fill(input.begin(),input.end(),0.f);input.back()=.25f; }
    if(fixture==3) {
      for(int i=0;i<N;++i) for(int j=0;j<D;++j) input[i*D+j]=100.f*i;
      input[D]=2;input[D+1]=4;input[D+2]=sqrtf(40.f);
      float distance=0;for(int j=0;j<D;++j) distance+=input[D+j]*input[D+j];
      if(distance!=RADIUS) return 1;
    }
    mean_shift::gpu::mean_shift(input.data(),base.data(),BLOCKS,THREADS);
    mean_shift_tiling(input.data(),tiled.data(),BLOCKS,THREADS);
    for(int i=0;i<N*D;++i) {
      if(!std::isfinite(base[i]) || std::memcmp(&base[i],&tiled[i],sizeof(float))) return 1;
      if(fixture==1 && base[i]!=input[i]) return 1;
      ++checked;
    }
    if(fixture==3) {
      float w=expf(-RADIUS/DBL_SIGMA_SQ),denominator=1+w;
      for(int j=0;j<D;++j) {
        float first=(w*input[D+j])/denominator,second=input[D+j]/denominator;
        if(base[j]!=first || base[D+j]!=second) return 1;
      }
    }
    if(fixture!=0) continue;
    // Full genuine10000-point independently organized wide Gaussian equation.
    // Boundary decisions explicitly use source FP32 distances; arithmetic oracle
    // uses wide weights/sums, not production helper calls or duplicate sweeps.
    for(int row=0;row<N;++row) {
      long double sums[D]={},denominator=0;
      for(int column=0;column<N;++column) {
        float distance=0;
        for(int j=0;j<D;++j) {
          float delta=input[row*D+j]-input[column*D+j];distance+=delta*delta;
        }
        if(distance>RADIUS) continue;
        long double weight=expl(-(long double)distance/32);
        denominator+=weight;
        for(int j=0;j<D;++j) sums[j]+=weight*input[column*D+j];
      }
      for(int j=0;j<D;++j) {
        long double expected=sums[j]/denominator;
        long double difference=fabsl(base[row*D+j]-expected);
        if(difference>1e-3L*fmaxl(1,fabsl(expected))) return 1;
        maximum=fmaxl(maximum,difference);++checked;
      }
    }
  }
  printf("PASS: %zu genuine Gaussian/naive-vs-staged/tail/isolated/origin fields; independent wide one-step maximum absolute error%.12Lg <=runbookscaled1e-3\n",checked,maximum);
}
