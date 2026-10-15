#include "kernels.h"
#include "oracle.h"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
static unsigned long long checks=0;
static void require(bool yes,const char *what) {
  ++checks;if(!yes){fprintf(stderr,"FAIL %s check%llu\n",what,checks);exit(1);}
}
static void fixture(int teams,int warps,int count,int dim,int pattern) {
  int aligned=(count+31)&~31,num=teams*warps;
  std::vector<ull>input(aligned);
  uint64_t random=0x123456789abcdef0ULL;
  for(int i=0;i<count;++i) {
    random^=random<<13;random^=random>>7;random^=random<<17;
    double d=(double)i;ull bits;memcpy(&bits,&d,8);
    const ull special[]={0,1,0xffff,0x10000,0xffffffff,0x100000000ULL,
      0x7ff0000000000000ULL,0xfff0000000000000ULL,0x7ff8000000000123ULL,
      0x8000000000000000ULL,0xffffffffffffffffULL,0x8000000000000001ULL};
    input[i]=pattern==0?0:pattern==1?bits:pattern==2?random:special[i%12];
  }
  int per=std::max(32,(aligned+num-1)/num);per=(per+31)&~31;
  std::vector<int>cut(num),end(num,-1);
  for(int w=0;w<num;++w)cut[w]=std::min((w+1)*per,aligned);
  if(count<aligned) {
    int last=0,prior=0;
    for(int x:cut){if(x>prior)last=x-prior;prior=x;}
    for(int i=count;i<aligned;++i)
      input[i]=last<=32?0:input[(i&~31)-(dim-i%dim)];
  }
  size_t capacity=(size_t)aligned/2*17;
  std::vector<char>out(capacity+2,(char)0x5a);
  for(int repeat=0;repeat<3;++repeat) {
    CompressionKernel(teams,warps*32,dim,input.data(),out.data()+1,cut.data(),end.data());
    require(out.front()==(char)0x5a && out.back()==(char)0x5a,"complete output canaries");
    for(int w=0;w<num;++w) {
      int start=w?cut[w-1]:0,n=cut[w]-start,base=start/2*17;
      auto ref=reference_packet(input.data()+start,n,dim);
      require(end[w]==base+(int)ref.size(),"source chunk endpoint");
      require(ref.empty() || memcmp(out.data()+1+base,ref.data(),ref.size())==0,"whole packet source-format bytes");
      std::vector<ull>back;
      require(decode_packet((unsigned char*)out.data()+1+base,ref.size(),n,dim,back),"independent decode shape");
      for(int i=0;i<n;++i)require(back[i]==input[start+i],"allIEEE words bitexact");
    }
  }
}
static void actual(const char *input_path,const char *compressed_path) {
  FILE *raw=fopen(input_path,"rb"),*packed=fopen(compressed_path,"rb");
  require(raw && packed,"actual files open");
  unsigned char h[7];require(fread(h,1,7,packed)==7,"actual source header");
  int teams=h[0],warps=h[1],dim=h[2];uint32_t count;memcpy(&count,h+3,4);
  require(teams>=1 && warps>=1 && warps<=32 && dim>=1 && dim<=32,"actual header geometry");
  int num=teams*warps,aligned=(count+31)&~31;
  int per=std::max(32,(aligned+num-1)/num);per=(per+31)&~31;
  std::vector<int>lengths(num);require(fread(lengths.data(),4,num,packed)==(size_t)num,"all chunk lengths");
  size_t checked=0,total=7+4*(size_t)num;
  for(int w=0;w<num;++w) {
    int start=std::min(w*per,aligned),stop=std::min((w+1)*per,aligned),n=stop-start;
    require(lengths[w]>=0 && lengths[w]<=n/2*17,"bounded actual chunk size");
    std::vector<unsigned char>packet(lengths[w]);
    require(packet.empty() || fread(packet.data(),1,packet.size(),packed)==packet.size(),"whole compressed chunk");
    std::vector<ull>back;
    require(decode_packet(packet.data(),packet.size(),n,dim,back),"actual independent decoder");
    std::vector<ull>original(n);
    size_t available=std::min((size_t)n,count-std::min((size_t)count,(size_t)start));
    require(!available || fread(original.data(),8,available,raw)==available,"actual input chunk");
    for(size_t i=0;i<available;++i) {
      require(back[i]==original[i],"full actual IEEE roundtrip");
      double expected=(double)(start+i);ull bits;memcpy(&bits,&expected,8);
      require(original[i]==bits,"all original authentic generated input words");
    }
    // Full native source count is aligned; partial padding source fixtures separate.
    if(available==(size_t)n) {
      auto reference=reference_packet(original.data(),n,dim);
      require(reference==packet,"actual entire source-format packet bytes");
    }
    checked+=available;total+=packet.size();
  }
  require(checked==count && fgetc(raw)==EOF && fgetc(packed)==EOF,"whole actual counts/no trailing bytes");
  fclose(raw);fclose(packed);
  printf("PASS actual teams=%d warps=%d dimensionality=%d words=%u bytes=%zu/all inputbits/source-format/independentdecode exact checks=%llu\n",teams,warps,dim,count,total,checks);
}
int main(int argc,char **argv) {
  if(argc==3){actual(argv[1],argv[2]);return 0;}
  if(argc!=1)return 1;
  require(clzll(0)==64,"CUDA zero leadingzeros");
  for(int bit=0;bit<64;++bit)require(clzll(1ULL<<bit)==63-bit,"all leadingzero positions");
  unsigned cases=0;
  for(int n:{1,31,32,33,63,64,65,257,1024,4097})
    for(int d:{1,2,3,7,16,31,32})for(int p=0;p<4;++p) {
      fixture(2,3,n,d,p);++cases;
    }
  fixture(255,8,65537,2,3);++cases;
  fixture(1,32,4096,32,2);++cases;
  const unsigned char truncated[]={0};std::vector<ull>decoded;
  require(!decode_packet(truncated,1,32,1,decoded),"truncated packet rejected");
  printf("PASS %u source-format/IEEE/sign/zero/prefix/predictor/chunk/geometry cases checks=%llu\n",cases,checks);
}
