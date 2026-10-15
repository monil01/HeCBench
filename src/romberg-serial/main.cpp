#include "kernel.h"
#include <math.h>
#include "reference.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <vector>
#include <exception>

static int positive(const char *s) {
  if(!*s)return 0;
  for(const char*p=s;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char*end;long n=std::strtol(s,&end,10);
  return errno||*end||n<=0||n>INT_MAX?0:static_cast<int>(n);
}
int main(int argc,char**argv)try {
  if(argc!=4){std::printf("Usage: %s <number of work-groups> <work-group size> <repeat>\n",argv[0]);return 1;}
  int nwg=positive(argv[1]),wgs=positive(argv[2]),repeat=positive(argv[3]);
  // Source shared array has 64 lanes; at least 17 publishers are required.
  if(!nwg||wgs<17||wgs>64||!repeat){std::fprintf(stderr,"Positive groups/repeat and 17 <= work-group size <= 64 required\n");return 1;}
  std::vector<double>result(nwg);
  const char*path=std::getenv("ROMBERG_STATE_FILE");
  FILE*state=nullptr;
  if(path&&*path){state=std::fopen(path,"wbx");if(!state){std::perror("Romberg state open");return 1;}}
  const long long header[5]={0x524f4d31,1,nwg,wgs,repeat};
  bool io=true;
  if(state)io=std::fwrite(header,sizeof(header),1,state)==1;
  if(!io){std::fclose(state);return 1;}
  double sum=0;
  long long observation=0;
  const auto start=std::chrono::steady_clock::now();
  for(int r=0;r<repeat;++r){
    romberg(0,15,result.data(),nwg,wgs);
    sum=0;for(int g=0;g<nwg;++g)sum+=result[g];
    if(state){
      const auto a=std::chrono::steady_clock::now();
      io=std::fwrite(result.data(),sizeof(double),nwg,state)==static_cast<size_t>(nwg)&&io;
      io=std::fwrite(&sum,sizeof(sum),1,state)==1&&io;
      observation+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-a).count();
    }
  }
  const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count()-observation;
  std::printf("Average kernel execution time: %f (s)\n",elapsed*1e-9f/repeat);
  double ref=reference(romberg_f,0,15,17,1e-7);
  bool ok=std::isfinite(sum)&&std::isfinite(ref)&&std::fabs(sum-ref)<=1e-7;
  std::printf("%s\n",ok?"PASS":"FAIL");
  if(state){if(std::fclose(state)!=0)io=false;}
  if(!io)std::fprintf(stderr,"Romberg actual-state write/close failed\n");
  return ok&&io?0:1;
}catch(const std::exception&e){std::fprintf(stderr,"Romberg error: %s\n",e.what());return 1;}
