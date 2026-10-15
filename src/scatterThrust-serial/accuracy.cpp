#include "scatter.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static uint64_t checks=0;
static void need(bool ok,const char*why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s checks=%llu\n",why,(unsigned long long)checks);std::exit(2);}}
static uint64_t word(const unsigned char*p,size_t width){
 if(width==1)return *p;
 if(width==2){uint16_t x;std::memcpy(&x,p,2);return x;}
 if(width==4){uint32_t x;std::memcpy(&x,p,4);return x;}
 uint64_t x;std::memcpy(&x,p,8);return x;
}
static uint64_t ieee(uint64_t v,int fraction,int bias){
 if(!v)return 0;
 int e=0;for(uint64_t t=v;t>>1;t>>=1)++e;uint64_t m;
 if(e<=fraction)m=v<<(fraction-e);
 else{int shift=e-fraction;m=v>>shift;uint64_t rem=v&((UINT64_C(1)<<shift)-1),half=UINT64_C(1)<<(shift-1);if(rem>half||(rem==half&&(m&1)))++m;if(m==(UINT64_C(1)<<(fraction+1))){m>>=1;++e;}}
 return uint64_t(e+bias)<<fraction|(m&((UINT64_C(1)<<fraction)-1));
}
static uint64_t truth(int type,uint64_t i){
 if(type==0)return i&255;
 if(type==1)return i&65535;
 if(type==2)return i&0xffffffffULL;
 if(type==3)return i;
 return type==4?ieee(i,23,127):ieee(i,52,1023);
}
static void fixtures(){
 for(uint64_t i:{0ULL,1ULL,127ULL,128ULL,255ULL,256ULL,32767ULL,32768ULL,65535ULL,65536ULL,16777215ULL,16777216ULL,16777217ULL,9007199254740991ULL,9007199254740992ULL,9007199254740993ULL}){
  float f=float(i);double d=double(i);uint32_t fb;uint64_t db;std::memcpy(&fb,&f,4);std::memcpy(&db,&d,8);
  need(ieee(i,23,127)==fb&&ieee(i,52,1023)==db,"independent integer IEEE rounding boundaries");
 }
 for(int type=0;type<6;type++)for(int n:{1,2,3,7,31,32,33,257,65537}){
  size_t w=type_width(type);std::vector<int64_t> idx(n),inverse(n);std::vector<unsigned char> in(size_t(n)*w),out(size_t(n)*w+2*w,0xa5);
  source_initialize(type,n,idx.data(),in.data());
  for(int i=0;i<n;i++)need(word(in.data()+size_t(i)*w,w)==truth(type,i),"all typed initializer modulo/IEEE bits");
  for(int pattern=0;pattern<3;pattern++){
   for(int i=0;i<n;i++)idx[i]=pattern==0?n-1-i:pattern==1?(i+3)%n:i;
   for(int i=0;i<n;i++)inverse[idx[i]]=i;
   std::memset(out.data(),0xa5,out.size());
   for(int repeat=0;repeat<3;repeat++)scatter_copy(type,n,idx.data(),in.data(),out.data()+w);
   for(size_t i=0;i<w;i++)need(out[i]==0xa5&&out[out.size()-1-i]==0xa5,"output canaries");
   // Independent inverse gather rather than production's indexed stores.
   for(int dst=0;dst<n;dst++)need(word(out.data()+size_t(dst+1)*w,w)==word(in.data()+size_t(inverse[dst])*w,w),"inverse gather permutation");
   if(pattern==0)need(source_native_check(type,n,out.data()+w),"literal source exact native predicate");
  }
 }
 std::printf("PASS fixtures checks=%llu\n",(unsigned long long)checks);
}
static void read(FILE*f,void*p,size_t n){need(std::fread(p,1,n,f)==n,"complete raw actual field");}
static void artifact(const char*path,bool standard){
 FILE*f=std::fopen(path,"rb");need(f,"open");uint64_t h[4];read(f,h,32);
 need(h[0]==0x5343544852555354ULL&&h[1]>=1&&h[1]<=uint64_t(INT64_MAX/8)&&h[2]>=1&&h[2]<=INT_MAX&&h[3]==6,"header");
 if(standard)need(h[1]==10000000&&h[2]==100,"original10m100");
 int64_t n=int64_t(h[1]);
 for(int type=0;type<6;type++){
  uint64_t rec[4];read(f,rec,32);size_t w=type_width(type);
  need(rec[0]==unsigned(type)&&rec[1]==w&&rec[2]==h[2]&&rec[3]==1,"all6actualdtype/native/call-count receipts");
  std::vector<int64_t> idx(n);std::vector<unsigned char> src(size_t(n)*w),out(size_t(n)*w),seen((uint64_t(n)+7)/8,0);
  read(f,idx.data(),size_t(n)*8);read(f,src.data(),src.size());read(f,out.data(),out.size());
  for(int64_t i=0;i<n;i++){
   need(idx[i]==n-1-i,"ALL actual reverse INT64 source map");
   need(idx[i]>=0&&idx[i]<n,"all map bounds");
   unsigned char mask=1u<<(idx[i]&7);need(!(seen[size_t(idx[i])>>3]&mask),"map injection");seen[size_t(idx[i])>>3]|=mask;
   need(word(src.data()+size_t(i)*w,w)==truth(type,uint64_t(i)),"ALL actual source typed modulo/IEEE initialization");
   need(word(out.data()+size_t(n-1-i)*w,w)==word(src.data()+size_t(i)*w,w),"ALL actual independent inverse coordinate scatter bits");
   need(word(out.data()+size_t(i)*w,w)==truth(type,uint64_t(n-1-i)),"ALL actual independent closed-form mathematical output (oracle only)");
  }
  for(int64_t i=0;i<n;i++)need((seen[size_t(i)>>3]>>(i&7))&1,"map surjection");
  need(source_native_check(type,n,out.data()),"ALL actual original sourceCPU native equality");
  need(scatter_calls(type)==0,"artifact no production kernel calls");
 }
 need(std::fgetc(f)==EOF&&!std::ferror(f),"EOF");need(!std::fclose(f),"close");
 std::printf("PASS ALLactual6dtype/maps/src/out/sourceCPU/integerIEEE-lowbits/bijection n=%lld checks=%llu\n",(long long)n,(unsigned long long)checks);
}
int main(int argc,char**argv){
 if(argc==1){fixtures();return 0;}
 if(argc==3&&(!std::strcmp(argv[1],"--capture")||!std::strcmp(argv[1],"--standard"))){artifact(argv[2],!std::strcmp(argv[1],"--standard"));return 0;}
 std::fprintf(stderr,"usage accuracy [--capture|--standard FILE]\n");return 1;
}
