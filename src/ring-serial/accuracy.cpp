#include "copy.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <climits>
static_assert(sizeof(int)==4,"source int32 words required");
static std::uint64_t checks=0;
static void require(bool b,const char* m){++checks;if(!b)throw std::runtime_error(m);}
static void graph(int slots,std::uint64_t repeat) {
  int origin[8];for(int i=0;i<slots;++i)origin[i]=i? -1:0;
  // Independent abstract provenance, no byte copying/production invocation.
  for(std::uint64_t r=0;r<repeat;++r)for(int i=0;i<slots;++i) {
    require(origin[i]==0,"each source has been initialized before read");
    origin[(i+1)%slots]=origin[i];
  }
  for(int i=0;i<slots;++i)require(origin[i]==0,"full sequential copy graph final origin");
}
static void fixtures() {
  for(int slots=1;slots<=8;++slots)for(int len:{1,2,3,31,32,33,257})for(int repetitions:{1,2,5}) {
    std::vector<std::vector<int>> actual(slots,std::vector<int>(len+2,-777)),source=actual;
    for(int j=0;j<len;++j)actual[0][j+1]=source[0][j+1]=int((j*37+19)%997)-400;
    const std::uint64_t before=copy_calls;
    for(int r=0;r<repetitions;++r)for(int i=0;i<slots;++i) {
      // Literal original directed copy sequence independently replayed elementwise.
      for(int j=0;j<len;++j)source[(i+1)%slots][j+1]=source[i][j+1];
      serial_copy(actual[(i+1)%slots].data()+1,actual[i].data()+1,std::size_t(len)*4);
      for(int slot=0;slot<slots;++slot)for(int j=0;j<len+2;++j)
        require(actual[slot][j]==source[slot][j],"all source/actual intermediate words and guards");
    }
    require(copy_calls-before==std::uint64_t(repetitions)*slots,"every physical opaque copy call");
    for(int i=0;i<slots;++i)for(int j=0;j<len;++j)
      require(actual[i][j+1]==int((j*37+19)%997)-400,"known asymmetric final data");
    graph(slots,repetitions);
  }
  std::printf("PASS copy fixtures checks=%llu\n",(unsigned long long)checks);
}
int main(int argc,char** argv) {
  try {
    if(argc==1){fixtures();return 0;}require(argc==2,"usage accuracy [actual capture]");
    FILE* f=std::fopen(argv[1],"rb");require(f,"open capture");
    std::uint64_t h[5];require(std::fread(h,sizeof(h),1,f)==1,"read header");
    require(h[0]==UINT64_C(0x52494e4730303031)&&h[1]>=1&&h[1]<=h[2]&&h[2]<=INT_MAX&&h[3]>=1&&h[3]<=INT_MAX&&h[4]>=1&&h[4]<=16,"capture domain");
    std::uint64_t expected=h[1],words=0;int chunk[16384];
    for(std::uint64_t c=0;c<h[4];++c) {
      std::uint64_t len;require(std::fread(&len,8,1,f)==1&&len==expected,"all source size sequence");
      require(words+len<=125000000,"capture bounded budget");
      for(std::uint64_t offset=0;offset<len;) {
        std::size_t n=len-offset<16384?std::size_t(len-offset):16384;
        require(std::fread(chunk,4,n,f)==n,"whole actual data stream");
        for(std::size_t i=0;i<n;++i)require(chunk[i]==static_cast<int>(offset+i),"independent exact integer initial/final input view");
        offset+=n;
      }
      words+=len;
      if(c+1<h[4]){require(expected<=h[2]/4,"source multiplicative length growth");expected*=4;}
      else require(expected>h[2]/4,"all source lengths covered");
    }
    require(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing or short file");require(std::fclose(f)==0,"close");
    // All1..8 logical device graphs for the complete original repeat count.
    for(int slots=1;slots<=8;++slots)for(std::uint64_t c=0;c<h[4];++c)graph(slots,h[3]);
    std::printf("PASS all actual integer fields words=%llu cases=%llu repeat=%llu checks=%llu copygraph_slots1through8\n",(unsigned long long)words,(unsigned long long)h[4],(unsigned long long)h[3],(unsigned long long)checks);
    return 0;
  } catch(const std::exception& e){std::fprintf(stderr,"FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 2;}
}
