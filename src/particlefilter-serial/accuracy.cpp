#define main benchmark_main
#include "main.cpp"
#undef main
#include "reference.h"
#include <algorithm>
#include <vector>
static unsigned long long checked=0;
static unsigned long long probability_checks=0;
static long double probability_max_error=0;
static bool floats(const float *actual,const float *expected,int n,const char *phase) {
  for (int i=0;i<n;++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || memcmp(actual+i,expected+i,4)) {
      printf("FAIL %s index=%d actual=%a expected=%a\n",phase,i,actual[i],expected[i]);return false;
    }
  }
  checked+=n;return true;
}
static bool integers(const int *actual,const int *expected,int n,const char *phase) {
  for (int i=0;i<n;++i) if (actual[i]!=expected[i]) {printf("FAIL %s index=%d\n",phase,i);return false;}
  checked+=n;return true;
}
static bool rng_video_checks() {
  const int fixtures[]={0,1,-1,INT_MAX,INT_MIN,12345,-1987654321};
  for (int initial:fixtures) {
    int actual=initial,expected=initial;
    for (int draw=0;draw<2000;++draw) {
      float x=randu(&actual,0),y=reference_uniform(expected);
      if (actual!=expected || memcmp(&x,&y,4)) return false;
      checked+=2;
    }
  }
  int seed=17;double mean=0,square=0;
  for (int i=0;i<100000;++i) {float value=randu(&seed,0);mean+=value;square+=(double)value*value;}
  mean/=100000;square=square/100000-mean*mean;
  if (fabs(mean-.5)>.01 || fabs(square-1.0/12)>.01) return false;
  for (int initial=1;initial<1000;++initial) {
    int actual=initial,expected=initial;
    float value=randn(&actual,0),source=reference_host_normal(expected);
    if (actual!=expected || memcmp(&value,&source,4)) return false;
    int wide_seed=initial;
    float u=reference_uniform(wide_seed),v=reference_uniform(wide_seed);
    long double normal=sqrtl(-2.L*logl(u))*cosl(2.L*(long double)PI*v);
    if (fabsl(value-normal)>1e-3L*std::max(1.L,fabsl(normal))) return false;
    ++checked;
  }
  if (roundFloat(.75f)!=0 || roundFloat(1.9f)!=1 || roundFloat(-1.9f)!=-1) return false;
  for (int width:{7,16,17}) for (int height:{7,9,16}) {
    int frames=4,actual_seed=1,expected_seed=1;
    std::vector<unsigned char> actual(width*height*frames);
    videoSequence(actual.data(),width,height,frames,&actual_seed);
    auto expected=reference_video(width,height,frames,expected_seed);
    if (actual_seed!=expected_seed || actual!=expected) return false;
    checked+=actual.size();
  }
  printf("PASS defined signed-wrap RNG/all draws, Gaussian source/independent math, uniform moments, video stencil/noise/bytewrap and source truncation\n");
  return true;
}
static bool cdf_checks() {
  float cdf[]={0,.1f,.1f,.75f,1},query[]={-1,0,.1f,.10001f,.75f,1,2};
  int known[]={0,0,1,3,3,4,4};
  for (int i=0;i<7;++i)
    if (findIndex(cdf,5,query[i])!=known[i] || reference_index(cdf,5,query[i])!=known[i]) return false;
  float x[]={10,20,30,40,50},y[]={-1,-2,-3,-4,-5},tx[7],ty[7];
  // All production elements/first>= ties/fallback with repeated CDF plateau.
  float px[5],py[5];resample_phase(x,y,cdf,query,px,py,5);
  for (int i=0;i<5;++i) if (px[i]!=x[known[i]] || py[i]!=y[known[i]]) return false;
  float tail_queries[]={1,2,0,.1f,.75f};int tail_known[]={4,4,0,1,3};
  resample_phase(x,y,cdf,tail_queries,px,py,5);
  for (int i=0;i<5;++i) if (px[i]!=x[tail_known[i]] || py[i]!=y[tail_known[i]]) return false;
  for (int i=0;i<7;++i) {tx[i]=x[known[i]];ty[i]=y[known[i]];}
  // Independent distribution diagnostic: inverse-CDF frequencies on equal grid.
  int frequency[5]={};
  for (int i=0;i<1000;++i) ++frequency[reference_index(cdf,5,(i+.5f)/1000.f)];
  if (frequency[0]!=0 || frequency[1]!=100 || frequency[2]!=0 || frequency[3]!=650 || frequency[4]!=250) return false;
  (void)tx;(void)ty;
  printf("PASS independent CDF first>=/plateau/ties/negative offsets/fallback and exact inverse distribution\n");
  return true;
}
static bool state_checks(int width,int height,int frames,int n,bool constant,int intensity=228) {
  std::vector<int> seeds(n);for (int i=0;i<n;++i) seeds[i]=i+1;
  int source_seed=seeds[0];
  std::vector<unsigned char> video(width*height*frames,intensity);
  if (!constant) {
    videoSequence(video.data(),width,height,frames,seeds.data());
    auto expected_video=reference_video(width,height,frames,source_seed);
    if (video!=expected_video || source_seed!=seeds[0]) return false;
    checked+=video.size();
  }
  ReferenceState r=reference_state(width,height,frames,n,seeds.data());
  int disk[81];strelDisk(disk,5);int count=0;for (int value:disk) count+=value;
  std::vector<int> offsets(count*2);getneighbors(disk,count,offsets.data(),5);
  if (count!=69 || offsets!=r.offsets) return false;
  int blocks=(n+BLOCK_SIZE-1)/BLOCK_SIZE;
  std::vector<float> x(n),y(n),px(n,float(height/2)),py(n,float(width/2)),likelihood(n),weights(n),partial(blocks),cdf(n),u(n);
  std::vector<int> indices(count*n);
  for (int frame=1;frame<frames;++frame) {
    likelihood_phase(x.data(),y.data(),px.data(),py.data(),indices.data(),offsets.data(),likelihood.data(),video.data(),weights.data(),seeds.data(),partial.data(),n,count,height,frames,frame,width*height*frames);
    reference_likelihood(r,video.data(),frame);
    if (!floats(x.data(),r.x.data(),n,"motionX") || !floats(y.data(),r.y.data(),n,"motionY") ||
        !integers(seeds.data(),r.seeds.data(),n,"motion seeds") || !integers(indices.data(),r.indices.data(),n*count,"likelihood indices") ||
        !floats(likelihood.data(),r.likelihood.data(),n,"likelihood") || !floats(weights.data(),r.weights.data(),n,"raw weights") ||
        !floats(partial.data(),r.partial.data(),blocks,"tree reduction")) return false;
    sum_phase(partial.data(),n);
    if (!(partial[0]>0) || !std::isfinite(partial[0])) return false;
    normalize_phase(weights.data(),partial.data(),cdf.data(),u.data(),seeds.data(),n);
    reference_normalize(r);
    if (!floats(partial.data(),r.partial.data(),blocks,"team sum") || !floats(weights.data(),r.weights.data(),n,"normalized weights") ||
        !floats(cdf.data(),r.cdf.data(),n,"ordered FP32 CDF") || !floats(u.data(),r.thresholds.data(),n,"Gaussian sampling thresholds") ||
        !integers(seeds.data(),r.seeds.data(),n,"resampling seeds")) return false;
    // Independent real categorical law at the original fallback bound. The
    // common prior 1/N and SCALE_FACTOR cancel algebraically in this law.
    long double largest=r.likelihood[0],denominator=0;
    for (float value:r.likelihood) largest=std::max(largest,(long double)value);
    for (float value:r.likelihood) denominator+=expl((long double)value-largest);
    long double mass=0;
    for (int i=0;i<n;++i) {
      long double expected=expl((long double)r.likelihood[i]-largest)/denominator;
      long double error=fabsl((long double)weights[i]-expected);
      probability_max_error=std::max(probability_max_error,error);++probability_checks;
      if (!std::isfinite(weights[i]) || weights[i]<0 || error>1e-3L) return false;
      mass+=weights[i];
    }
    if (fabsl(mass-1)>1e-3L) return false;
    resample_phase(x.data(),y.data(),cdf.data(),u.data(),px.data(),py.data(),n);
    reference_resample(r);
    if (!floats(px.data(),r.px.data(),n,"resampled X") || !floats(py.data(),r.py.data(),n,"resampled Y")) return false;
    printf("PASS source CPU/all-state frame=%d n=%d every index/seed/likelihood/tree/sum/normalized weight/CDF/u/resample exact\n",frame,n);fflush(stdout);
  }
  if (!constant && width==128 && height==128 && frames==10 && n==400000) {
    float xe=0,ye=0;
    for (int i=0;i<n;++i) {xe+=r.x[i]*r.weights[i];ye+=r.y[i]*r.weights[i];}
    float distance=sqrt(pow((float)(xe-height/2),2)+pow((float)(ye-width/2),2));
    FILE *file=fopen("source_expected_output.txt","w");if (!file) return false;
    fprintf(file,"XE: %lf\nYE: %lf\ndistance: %lf\n",xe,ye,distance);fclose(file);
  }
  return true;
}
int main(int argc,char **argv) {
  if (argc==2 && strcmp(argv[1],"--full")==0) {
    if (!state_checks(128,128,10,400000,false)) return 1;
  } else if (argc==2 && strcmp(argv[1],"--metadata-source-limitation")==0) {
    // Retain the prior diagnostic CLI as a strict finite regression. This now
    // requires valid normalized probabilities and rejects every NaN.
    if (!state_checks(200,200,200,10000,false)) return 1;
  } else {
    if (!rng_video_checks() || !cdf_checks()) return 1;
    for (int n:{1,2,BLOCK_SIZE-1,BLOCK_SIZE,BLOCK_SIZE+1,2*BLOCK_SIZE+3})
      if (!state_checks(17,19,4,n,true)) return 1;
    if (!state_checks(32,32,5,513,false)) return 1;
    for (int intensity:{0,100,255}) for (int n:{1,2,255,256,257})
      if (!state_checks(17,19,4,n,true,intensity)) return 1;
  }
  printf("PASS independent particlefilter exact_checks=%llu probability_checks=%llu max_probability_error=%.17Lg\n",checked,probability_checks,probability_max_error);
  return 0;
}
