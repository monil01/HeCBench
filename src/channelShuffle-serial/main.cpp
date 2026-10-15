#include "kernel.h"
#include "reference.h"
#include "capture.h"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
static bool positive(const char* s,int& v) {
  char* end; errno=0; long x=strtol(s,&end,10);
  if(errno || !*s || *end || x<=0 || x>INT_MAX) return false;
  v=static_cast<int>(x); return true;
}
int main(int argc,char* argv[]) {
  int groups,width,height,repeat;
  if(argc!=5 || !positive(argv[1],groups) || !positive(argv[2],width) ||
     !positive(argv[3],height) || !positive(argv[4],repeat) || 32%groups ||
     uint64_t(width)*height>uint64_t(INT_MAX)/(64*512)) {
    fprintf(stderr,"Usage: %s <group size dividing 32> <width> <height> <repeat>; positive int-safe sizes\n",argv[0]);
    return 1;
  }
  const char* capture=getenv("CHANNEL_SHUFFLE_CAPTURE");
  const char* compare=getenv("CHANNEL_SHUFFLE_COMPARE");
  bool forecast=getenv("CHANNEL_SHUFFLE_FORECAST")!=nullptr;
  if((capture && compare) || (forecast && (capture || compare))) {
    fprintf(stderr,"Evidence modes mutually exclusive\n"); return 1;
  }
  FILE* f=nullptr;
  if(capture) f=fopen(capture,"wbx");
  if(compare) f=fopen(compare,"rb");
  if((capture || compare) && !f) { perror("capture"); return 1; }
  uint32_t header[4]={0x43534846,1,uint32_t(repeat),36},wire[4];
  if(capture && fwrite(header,1,16,f)!=16) { fclose(f); return 1; }
  if(compare && (fread(wire,1,16,f)!=16 || wire[0]!=header[0] ||
                 wire[1]!=header[1] || !wire[2] || wire[3]!=header[3])) {
    fprintf(stderr,"Capture header mismatch\n"); fclose(f); return 1;
  }
  if(compare) printf("Actual snapshot repeats=%u; this run physical repeats=%d (no computation read from snapshot)\n",wire[2],repeat);
  uint64_t encoded=16,actual_words=0;
  int failures=0;
  for(int n=1;n<=64;n*=4) {
    for(int c=32;c<=512;c*=4) {
      printf("\n(N=%d C=%d W=%d H=%d)\n",n,c,width,height); fflush(stdout);
      int numel=n*c*width*height;
      size_t bytes=static_cast<size_t>(numel)*sizeof(float);
      float* x=static_cast<float*>(malloc(bytes));
      float* y=static_cast<float*>(malloc(bytes));
      float* ref=static_cast<float*>(malloc(bytes));
      if(!x || !y || !ref) {
        fprintf(stderr,"Allocation failed\n"); free(x);free(y);free(ref);
        if(f) fclose(f);
        return 1;
      }
      for(int i=0;i<numel;++i) x[i]=static_cast<float>(i)/numel;
      Field h={uint32_t(n),uint32_t(c),uint32_t(width),uint32_t(height),uint32_t(groups),0,uint32_t(numel)};
      bool evidence=true;
      if(f || forecast) evidence=actual_field(f,h,x,!compare,encoded);
      long time=0;
      channel_shuffle_nhwc(x,n,c,groups,numel,y,time,repeat);
      ChannelShuffleNHWC_cpu(x,n,c,groups,numel,ref,time,repeat);
      if(memcmp(y,ref,bytes)) {
        ++failures; printf("Failed to pass channel shuffle (NHWC) check\n");
      } else printf("Average time of channel shuffle (NHWC): %f (ms)\n",(time*1e-6f)/repeat);
      h.kind=1;
      if(f || forecast) evidence=actual_field(f,h,y,!compare,encoded) && evidence;
      channel_shuffle_nchw(x,n,c,groups,numel,y,time,repeat);
      ChannelShuffleNCHW_cpu(x,n,c,groups,numel,ref,time,repeat);
      if(memcmp(y,ref,bytes)) {
        ++failures; printf("Failed to pass channel shuffle (NCHW) check\n");
      } else printf("Average time of channel shuffle (NCHW): %f (ms)\n",(time*1e-6f)/repeat);
      h.kind=2;
      if(f || forecast) evidence=actual_field(f,h,y,!compare,encoded) && evidence;
      free(x);free(y);free(ref);
      if(!evidence) {
        fprintf(stderr,"Actual field capture/compare failed\n"); if(f)fclose(f); return 1;
      }
      actual_words+=uint64_t(numel)*3;
      if(f || forecast) printf("Actual fields cumulative encoded bytes=%llu words=%llu; both source memcmp complete\n",
        static_cast<unsigned long long>(encoded),static_cast<unsigned long long>(actual_words));
      if((f || forecast) && encoded>5900000000ULL) {
        fprintf(stderr,"Capture budget exceeded\n"); if(f)fclose(f); return 1;
      }
      fflush(stdout);
    }
  }
  if(compare && fgetc(f)!=EOF) { fprintf(stderr,"Trailing capture data\n"); fclose(f); return 1; }
  if(f && fclose(f)!=0) { perror("capture close"); return 1; }
  printf("%s\n",failures?"FAIL":"PASS");
  return failures?2:0;
}
