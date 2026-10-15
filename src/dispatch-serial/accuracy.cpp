#include "stats.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <iterator>
#include <string>
static unsigned long long checks=0,failures=0;
static void need(bool ok,const char* why){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s\n",why);}
// Literal original OMP std::for_each arithmetic, not the independent oracle.
static TimingStats source_stats(const std::array<float,TOTAL_RUN_COUNT>& a,int batch){
  float total_us=0.f,mean_us=0.f,stddev_us=0.f;
  auto first=std::next(a.begin(),WARMUP_RUN_COUNT),last=a.end();
  std::for_each(first,last,[&](const float& run_ms){total_us+=(run_ms*1000)/batch;});
  mean_us=total_us/TIMING_RUN_COUNT;total_us=0;
  std::for_each(first,last,[&](const float& run_ms){float dev_us=((run_ms*1000)/batch)-mean_us;total_us+=dev_us*dev_us;});
  stddev_us=sqrtf(total_us/TIMING_RUN_COUNT);return{mean_us,stddev_us};
}
static void compare(const std::array<float,TOTAL_RUN_COUNT>& a,int batch,TimingStats observed){
  TimingStats source=source_stats(a,batch),production=timing_stats(a,batch);
  need(std::memcmp(&source,&observed,sizeof source)==0,"actual statistics original source bits");
  need(std::memcmp(&production,&observed,sizeof observed)==0,"actual statistics current helper bits");
  // Independent wide population moments in converted microseconds per call.
  long double sum=0,squares=0;
  for(int j=WARMUP_RUN_COUNT;j<TOTAL_RUN_COUNT;++j){
    need(std::isfinite(a[j])&&a[j]>=0,"timed samples finite nonnegative");
    long double v=(long double)a[j]*1000/batch;sum+=v;squares+=v*v;
  }
  long double mean=sum/TIMING_RUN_COUNT;
  long double variance=squares/TIMING_RUN_COUNT-mean*mean;
  // The subtraction may lose <longdouble epsilon on constant sequences.
  if(variance<0&&std::fabs(variance)<1e-15L*std::max(1.L,mean*mean))variance=0;
  long double sd=std::sqrt(variance);
  need(std::isfinite(observed.mean_us)&&std::isfinite(observed.stddev_us),"finite native mean/stddev");
  need(std::fabs(observed.mean_us-mean)<=1e-3L*std::max(1.L,std::fabs(mean)),"independent mean fixed runbook tolerance");
  need(std::fabs(observed.stddev_us-sd)<=1e-3L*std::max(1.L,sd),"independent population SD fixed runbook tolerance");
}
static void fixtures(){
  std::array<float,TOTAL_RUN_COUNT> a{};
  for(int batch:{1,1000}){
    a.fill(.001f*batch);
    for(int j=0;j<WARMUP_RUN_COUNT;++j)a[j]=std::numeric_limits<float>::infinity();
    TimingStats s=timing_stats(a,batch);need(s.mean_us==1.f&&s.stddev_us==0.f,"constant1us/zeroSD and discarded infinite warmups");compare(a,batch,s);
    for(int j=WARMUP_RUN_COUNT;j<TOTAL_RUN_COUNT;++j)a[j]=(j%2?0.002f:0.f)*batch;
    s=timing_stats(a,batch);need(s.mean_us==1.f&&s.stddev_us==1.f,"known alternating0/2us populationSD1");compare(a,batch,s);
    a.fill(0);a.back()=1.f*batch;s=timing_stats(a,batch);
    need(s.mean_us==1.f&&std::fabs(s.stddev_us-std::sqrt(999.L))<1e-4L,"known one-outlier population variance999");compare(a,batch,s);
    for(int j=0;j<TOTAL_RUN_COUNT;++j)a[j]=((j*13)%101)*.0001f*batch;
    compare(a,batch,timing_stats(a,batch));
  }
  need(TOTAL_RUN_COUNT==1100&&TIMING_RUN_COUNT==1000&&WARMUP_RUN_COUNT==100,"source1100samples/100warm/1000timed");
  need(2ULL*TOTAL_RUN_COUNT+1ULL*TOTAL_RUN_COUNT*BATCH_SIZE==1102200,"source allstage physical call algebra");
}
static void read(FILE* f,void* p,std::size_t size){if(std::fread(p,1,size,f)!=size){std::fprintf(stderr,"Truncated timing capture\n");std::exit(2);}}
static int actual(const char* dir){
  for(unsigned stage=0;stage<3;++stage){
    char path[4096];int len=std::snprintf(path,sizeof(path),"%s/stage%u.bin",dir,stage);
    if(len<0||std::size_t(len)>=sizeof(path))return 2;
    FILE* f=std::fopen(path,"rb");if(!f){std::perror(path);return 2;}
    unsigned batch=stage==2?BATCH_SIZE:1;
    std::uint32_t h[6],want[6]={0x44535031,1,stage,WARMUP_RUN_COUNT,TIMING_RUN_COUNT,batch};
    read(f,h,sizeof h);need(std::memcmp(h,want,sizeof h)==0,"exact stage/warmup/batch header");
    std::array<float,TOTAL_RUN_COUNT> samples;TimingStats stored;
    read(f,samples.data(),samples.size()*sizeof(float));read(f,&stored,sizeof stored);
    need(std::fgetc(f)==EOF&&!std::ferror(f),"exact actual sample count/EOF");need(std::fclose(f)==0,"capture close");
    for(float v:samples)need(std::isfinite(v)&&v>=0,"ALL actual raw sample finite nonnegative");
    compare(samples,batch,stored);
    std::printf("actual stage%u samples1100/warm100/timed1000/batch%u source+independentstats PASS\n",stage,batch);
  }
  return 0;
}
int main(int argc,char** argv){
  if(argc==1)fixtures();
  else if(argc==3&&std::strcmp(argv[1],"--check-dir")==0){if(actual(argv[2]))return 2;}
  else if(argc==2&&std::strcmp(argv[1],"--bad-batch")==0){std::array<float,TOTAL_RUN_COUNT> a{};timing_stats(a,0);return 2;}
  else return 2;
  std::printf("%s statisticschecks=%llu failures=%llu (empty source kernel has no numerical fields)\n",failures?"FAIL":"PASS",checks,failures);
  return failures?1:0;
}
