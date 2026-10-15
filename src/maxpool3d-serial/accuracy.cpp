#include "pool.h"
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <climits>
static unsigned long long checks=0;
static void need(bool ok,const char *why){++checks;if(!ok){std::fprintf(stderr,"FAIL %s checks=%llu\n",why,checks);std::exit(2);}}
static uint32_t bits(float x){uint32_t b;std::memcpy(&b,&x,4);return b;}
struct Rng {
  uint32_t state[31];int front=3,rear=0;
  explicit Rng(uint32_t seed){state[0]=seed;for(int i=1;i<31;i++)state[i]=16807ull*state[i-1]%2147483647;for(int i=0;i<310;i++)next();}
  uint32_t next(){uint32_t v=state[front]+state[rear];state[front]=v;if(++front==31)front=0;if(++rear==31)rear=0;return v>>1;}
};
static void get(FILE *f,void *p,size_t n){need(std::fread(p,1,n,f)==n,"complete capture");}
static float decode(unsigned x){return float(x)/255.0f;}
static void artifact(const char *path,bool standard){
  FILE *f=std::fopen(path,"rb");need(f!=nullptr,"capture open");uint32_t h[6];get(f,h,sizeof(h));
  need(h[0]==0x504f4f4c&&h[1]==1,"magic/version");
  uint32_t w=h[2],height=h[3],c=h[4],repeat=h[5];
  need(w&&height&&c&&repeat&&uint64_t(w)*height<=INT_MAX&&uint64_t(w)*height*c<=INT_MAX,"source dimensions");
  if(standard)need(w==2048&&height==2048&&c==96&&repeat==100,"full original standard");
  size_t ni=size_t(w)*height*c,no=size_t(w/2)*(height/2)*c;
  std::vector<unsigned char> input(ni),gold(no),output(no);
  get(f,input.data(),ni);get(f,gold.data(),no);get(f,output.data(),no);
  need(std::fgetc(f)==EOF&&!std::ferror(f),"no trailing bytes");need(!std::fclose(f),"capture close");
  Rng rng(2);
  std::vector<float> decoded(ni),cpu(no);
  for(size_t i=0;i<ni;i++) {need(input[i]==rng.next()%256,"ALLactual input independent RNG");decoded[i]=decode(input[i]);}
  // Separate literal original CPU reference, never production.
  pool_source(decoded.data(),cpu.data(),int(w),int(height),int(c));
  for(size_t i=0;i<no;i++) {need(bits(cpu[i])==bits(decode(gold[i])),"ALLactual nativegold source bits");need(bits(cpu[i])==bits(decode(output[i])),"ALLactual production source bits");}
  // Independently derive each 2x2 order statistic from integer dictionary
  // codes: exact max commutes with strictly increasing rational x/255.
  for(uint32_t z=0;z<c;z++)for(uint32_t y=0;y<height/2;y++)for(uint32_t x=0;x<w/2;x++){
    size_t k=(size_t(z)*height+2*y)*w+2*x;
    unsigned char values[4]={input[k],input[k+1],input[k+w],input[k+w+1]};
    std::sort(values,values+4);
    size_t o=(size_t(z)*(height/2)+y)*(w/2)+x;
    need(output[o]==values[3]&&gold[o]==values[3],"ALLactual mathematical order statistic");
    long double real=static_cast<long double>(values[3])/255;
    need(std::fabs(static_cast<long double>(decode(output[o]))-real)<=3e-8L,"rational normalization FP32 rounding bound");
  }
  std::printf("PASS wholeactual source+independent RNG/orderstat/rational math input=%zu outputs=%zu checks=%llu\n",ni,no,checks);
}
static void fixtures(){
  Rng r(2);std::srand(2);for(int i=0;i<100000;i++)need(r.next()==unsigned(std::rand()),"independent glibc random stream");
  for(int w:{1,2,3,4,7,16,17,31,32,33,63})for(int h:{1,2,3,4,9,16,17})for(int c:{1,2,3}){
    size_t ni=size_t(w)*h*c,no=size_t(w/2)*(h/2)*c;
    std::vector<float> in(ni),out(no+2),gold(no);out.front()=out.back()=-999;
    for(size_t i=0;i<ni;i++)in[i]=float(int(i*37%203)-101);
    for(int rep=0;rep<3;rep++){
      pool_kernel(in.data(),out.data()+1,w,h,c);pool_source(in.data(),gold.data(),w,h,c);
      need(out.front()==-999&&out.back()==-999,"tail guards");
      for(int z=0;z<c;z++)for(int y=0;y<h/2;y++)for(int x=0;x<w/2;x++){
        size_t k=(size_t(z)*h+2*y)*w+2*x;float v[5]={0,in[k],in[k+1],in[k+w],in[k+w+1]};std::sort(v,v+5);
        size_t o=(size_t(z)*(h/2)+y)*(w/2)+x;
        need(out[o+1]==v[4]&&bits(out[o+1])==bits(gold[o]),"zero-clamped order statistic/source bits including all-negative/odd tails/images");
      }
    }
  }
  float asymmetric[8]={1,2,100,99,3,4,98,97},out[2];pool_kernel(asymmetric,out,4,2,1);need(out[0]==4&&out[1]==100,"known perimage2x2 not3Ddepthpool");
  for(unsigned x=0;x<256;x++)need(std::fabs(static_cast<long double>(decode(x))-static_cast<long double>(x)/255)<=3e-8L,"all256dictionary rounding");
  std::printf("PASS source/independent fixtures checks=%llu\n",checks);
}
int main(int argc,char **argv){if(argc==1){fixtures();return 0;}if(argc==2){artifact(argv[1],false);return 0;}if(argc==3&&!std::strcmp(argv[1],"--standard")){artifact(argv[2],true);return 0;}return 2;}
