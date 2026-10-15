// Tests only. Independent loop-based, fully padded one-block MD5 arithmetic.
#include "hash.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static unsigned long long checks=0,failures=0;
static void need(bool ok,const char* why){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",why,checks);}
static std::uint32_t rol(std::uint32_t x,int r){return (x<<r)|(x>>(32-r));}
static void math_md5(const unsigned char* data,unsigned len,unsigned int out[4]){
  std::uint32_t m[16]={};for(unsigned i=0;i<len;++i)m[i/4]|=std::uint32_t(data[i])<<(8*(i%4));
  m[len/4]|=0x80U<<(8*(len%4));m[14]=len*8;
  std::uint32_t a=0x67452301,b=0xefcdab89,c=0x98badcfe,d=0x10325476;
  const int shifts[4][4]={{7,12,17,22},{5,9,14,20},{4,11,16,23},{6,10,15,21}};
  for(unsigned i=0;i<64;++i){
    std::uint32_t f,g;
    if(i<16){f=(b&c)|(~b&d);g=i;}
    else if(i<32){f=(d&b)|(~d&c);g=(5*i+1)%16;}
    else if(i<48){f=b^c^d;g=(3*i+5)%16;}
    else{f=c^(b|~d);g=(7*i)%16;}
    std::uint32_t k=std::uint32_t(std::floor(std::ldexp(std::fabs(std::sin((long double)(i+1))),32)));
    std::uint32_t next=b+rol(a+f+k+m[g],shifts[i/16][i%4]);a=d;d=c;c=b;b=next;
  }
  out[0]=a+0x67452301U;out[1]=b+0xefcdab89U;out[2]=c+0x98badcfeU;out[3]=d+0x10325476U;
}
struct RandomBits{
  std::uint32_t state[31];int front=3,rear=0;
  RandomBits(){state[0]=12345;for(int i=1;i<31;++i)state[i]=std::uint64_t(state[i-1])*16807%2147483647;for(int i=0;i<310;++i)next();}
  std::uint32_t next(){state[front]+=state[rear];auto x=state[front]>>1;front=(front+1)%31;rear=(rear+1)%31;return x;}
};
static void check_hash(const unsigned char key[8],unsigned len){
  unsigned int source[4],math[4];md5_bytes(key,len,source);math_md5(key,len,math);
  need(std::memcmp(source,math,16)==0,"originalunrolledMD5 vs independent64round/padding/sineconstants");
}
static void fixtures(){
  for(const char* text:{"","a","abc"}){
    unsigned char key[8]={};std::memcpy(key,text,std::strlen(text));unsigned int digest[4];md5_bytes(key,std::strlen(text),digest);
    const char* expected=!*text?"D41D8CD98F00B204E9800998ECF8427E":std::strlen(text)==1?"0CC175B9C0F1B6A831C399E269772661":"900150983CD24FB0D6963F7D28E17F72";
    need(AsHex((unsigned char*)digest,16)==expected,"publishedMD5knownvectors");check_hash(key,std::strlen(text));
  }
  for(unsigned word=0;word<65536;++word){unsigned char key[8]={};key[0]=word;key[1]=word>>8;check_hash(key,2);}
  std::uint32_t rng=0x12345678;
  for(unsigned len=0;len<=7;++len)for(int sample=0;sample<1000;++sample){unsigned char key[8]={};for(unsigned j=0;j<len;++j){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;key[j]=rng;}check_hash(key,len);}
  for(int len=1;len<=4;++len){int count=FindKeyspaceSize(len,3);need(count==int(std::pow(3,len)),"keyspaceintegerpower");
    for(int index=0;index<count;++index){unsigned char key[8]={},want[8]={};unsigned v=index;for(int j=0;j<8;++j){want[j]=v%3;v/=3;}IndexToKey(index,len,3,key);need(!std::memcmp(key,want,8),"ALLsmallbase3indexdigits");
      unsigned int target[4];math_md5(key,len,target);
      for(int mode=0;mode<=1;++mode){int found=-1;unsigned char result[8]={};unsigned int digest[4]={};
        if(mode)FindKeyWithDigest_GPU(target,len,3,&found,result,digest);else FindKeyWithDigest_CPU(target,len,3,&found,result,digest);
        need(found==index&&!std::memcmp(result,want,8)&&!std::memcmp(digest,target,16),"bothoriginalsearchpaths ALLsmalltargets independentMD5/index");
      }
    }
  }
  need(FindKeyspaceSize(-1,2)==-1&&FindKeyspaceSize(8,2)==-1&&FindKeyspaceSize(2,0)==-1&&FindKeyspaceSize(7,70)==-1,"geometry/overflowguards");
  RandomBits r;srandom(12345);for(int i=0;i<100000;++i)need(r.next()==(unsigned)random(),"independentglibcseed12345");
  std::puts("fixtures exhaustive65536twobyte/8000alllengthsamples/knownMD5vectors/bothsearches/base3/RNG");
}
static void read(FILE* f,void* data,std::size_t size){if(std::fread(data,1,size,f)!=size){std::fprintf(stderr,"Truncated MD5 actualcapture\n");std::exit(2);}}
static void actual(const char* path,int model,int passes){
  FILE* f=std::fopen(path,"rb");if(!f){std::perror(path);std::exit(2);}
  std::uint32_t h[4],want[4]={0x4d443531,1,(unsigned)model,(unsigned)passes};read(f,h,sizeof h);need(!std::memcmp(h,want,sizeof h),"capturemodel/passesheader");if(failures){std::fclose(f);return;}
  int lengths[]={7,5,6,5},bases[]={10,35,25,70};
  for(int size=1;size<=4;++size){RandomBits rng;int len=lengths[size-1],base=bases[size-1];std::uint64_t count=1;for(int i=0;i<len;++i)count*=base;
    need(count==(unsigned)FindKeyspaceSize(len,base),"ALLnativekeyspacesexactindependentpower");
    for(int pass=0;pass<passes;++pass){
      std::uint32_t shape[4],expected[4]={(unsigned)size,(unsigned)len,(unsigned)base,(unsigned)pass};read(f,shape,sizeof shape);need(!std::memcmp(shape,expected,sizeof shape),"ALLfamilies/fullrequestedpasses/recordorder");
      int index,found;unsigned char key[8],foundkey[8];unsigned int target[4],digest[4];
      read(f,&index,4);read(f,key,8);read(f,target,16);read(f,&found,4);read(f,foundkey,8);read(f,digest,16);
      need(index==int(rng.next()%count),"ALLactualtargetsourceRNGindices");unsigned v=index;unsigned char digits[8]={};for(auto& d:digits){d=v%base;v/=base;}
      need(!std::memcmp(key,digits,8)&&!std::memcmp(foundkey,digits,8)&&found==index,"ALLactualtargetandfoundkeys independentbaseencoding");
      unsigned int math[4];math_md5(digits,len,math);need(!std::memcmp(target,math,16)&&!std::memcmp(digest,math,16),"ALLactual128bitinput/outputdigests independentMD5");
    }
  }
  need(std::fgetc(f)==EOF&&!std::ferror(f),"exactactualcapturelength");need(std::fclose(f)==0,"captureclose");
  std::printf("ALL%dactualsource-RNG/index/key/digestrecords checked; no discardedintermediatecaptureclaim\n",4*passes);
}
int main(int argc,char** argv){
  if(argc==1)fixtures();
  else if(argc==5&&!std::strcmp(argv[1],"--check"))actual(argv[2],std::atoi(argv[3]),std::atoi(argv[4]));
  else if(argc==2&&!std::strcmp(argv[1],"--bad-geometry")){unsigned char key[8]={};unsigned int d[4];md5_bytes(key,8,d);return 2;}
  else return 2;
  std::printf("%s checks=%llu failures=%llu\n",failures?"FAIL":"PASS",checks,failures);return failures?1:0;
}
