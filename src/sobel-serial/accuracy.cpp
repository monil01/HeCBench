// Independent integer 3x3 convolution and integer-square-root oracle, tests only.
#include "sobel.h"
#include "bitmap_guard.h"
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
static unsigned long long checks=0,failures=0,cases=0;
static void need(bool ok,const char* what){++checks;if(!ok&&failures++<8)std::fprintf(stderr,"FAIL %s at%llu\n",what,checks);}
static unsigned isqrt(unsigned q){unsigned low=0,high=2048;while(low+1<high){unsigned mid=(low+high)/2;if(mid*mid<=q)low=mid;else high=mid;}return low;}
static void independent(const uchar4* input,uchar4* out,int width,int height){
  const int xmask[9]={1,0,-1,2,0,-2,1,0,-1},ymask[9]={1,2,1,0,0,0,-1,-2,-1};
  for(int y=0;y<height;++y)for(int x=0;x<width;++x)for(int channel=0;channel<4;++channel){
    unsigned value=0;
    if(x>0&&x+1<width&&y>0&&y+1<height){
      int gx=0,gy=0,at=0;
      for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx,++at){const unsigned char* p=(const unsigned char*)(input+(y+dy)*width+x+dx);gx+=xmask[at]*p[channel];gy+=ymask[at]*p[channel];}
      value=std::min(255U,isqrt(unsigned(gx*gx+gy*gy))/2);
    }
    ((unsigned char*)(out+y*width+x))[channel]=value;
  }
}
static void fixtures(){
  // All possible squared integer-gradient sums are <=2*1020^2. FP32's
  // sqrt spacing cannot cross the adjacent integer threshold in this range.
  for(unsigned q=0;q<=2080800;++q){float source=std::sqrt(float(q))/2.f;unsigned actual=source>255?255:unsigned(source);need(actual==std::min(255U,isqrt(q)/2),"ALLpossibleintegergradientnorm sourceFP32/truncateclamp vs integerisqrt");}
  std::uint32_t random=1234567;
  for(int height:{1,2,3,4,7,16,31})for(int width:{1,2,3,4,7,16,31})for(int pattern=0;pattern<8;++pattern){
    ++cases;int n=width*height;std::vector<uchar4> input(n),copy,actual(n+2),source(n),math(n);
    for(int j=0;j<n;++j)for(int c=0;c<4;++c){int x=j%width,y=j/width;unsigned char v=0;
      if(pattern==1)v=255;
      if(pattern==2)v=x*3+c*7;
      if(pattern==3)v=y*5+c*17;
      if(pattern==4)v=((x+y+c)%2)*255;
      if(pattern==5)v=j==n/2?255:0;
      if(pattern==6){random^=random<<13;random^=random>>17;random^=random<<5;v=random;}
      if(pattern==7)v=(x*7+y*11+c*23)%256;
      ((unsigned char*)&input[j])[c]=v;
    }
    copy=input;std::memset(actual.data(),0,actual.size()*4);std::memset(actual.data(),0xa5,4);std::memset(actual.data()+n+1,0x5a,4);
    sobel_filter(input.data(),actual.data()+1,width,height);reference(source.data(),input.data(),width,height,4);independent(input.data(),math.data(),width,height);
    for(int j=0;j<n*4;++j){need(((unsigned char*)(actual.data()+1))[j]==((unsigned char*)source.data())[j],"ALLfixturebytes originalCPU");need(((unsigned char*)(actual.data()+1))[j]==((unsigned char*)math.data())[j],"ALLfixturebytes independentintegerconvolution");}
    for(int c=0;c<4;++c){need(((unsigned char*)actual.data())[c]==0xa5,"leftoutputcanary");need(((unsigned char*)(actual.data()+n+1))[c]==0x5a,"rightoutputcanary");}
    need(!std::memcmp(input.data(),copy.data(),n*4),"inputimmutability");
    sobel_filter(input.data(),actual.data()+1,width,height);need(!std::memcmp(actual.data()+1,source.data(),n*4),"repeatfulloutput");
  }
  std::printf("fixtures cases=%llu/allchannels/borders/impulses/gradients/saturation/sourceintegernorm/all2080801norms\n",cases);
}
static void read(FILE* f,void* p,std::size_t size){if(std::fread(p,1,size,f)!=size){std::fprintf(stderr,"Truncated Sobel capture\n");std::exit(2);}}
static std::vector<uchar4> image(const char* path,unsigned& width,unsigned& height){
  if(!sobel_bitmap_guard(path)){std::fprintf(stderr,"Invalid source-compatible BMP\n");std::exit(2);}
  FILE* f=std::fopen(path,"rb");if(!f)std::exit(2);std::fseek(f,0,SEEK_END);long size=std::ftell(f);std::rewind(f);std::vector<unsigned char> bytes(size);read(f,bytes.data(),size);need(std::fclose(f)==0,"BMPclose");
  auto u32=[&](int at){return std::uint32_t(bytes[at])|(std::uint32_t(bytes[at+1])<<8)|(std::uint32_t(bytes[at+2])<<16)|(std::uint32_t(bytes[at+3])<<24);};
  width=u32(18);height=u32(22);unsigned offset=u32(10),bits=bytes[28];std::vector<uchar4> pixels(width*height);
  // Preserve original SDK storage-row order: no vertical image flip.
  for(unsigned j=0;j<width*height;++j){
    unsigned at=bits==24?offset+3*j:54+4*bytes[offset+j];
    // Source SDK swaps BGR for24-bit data, but assigns8-bit palette uchar4
    // raw bytes directly: preserve that distinct source channel interpretation.
    pixels[j]=bits==24?uchar4{bytes[at+2],bytes[at+1],bytes[at],255}:uchar4{bytes[at],bytes[at+1],bytes[at+2],bytes[at+3]};
  }
  return pixels;
}
static void actual(const char* capture,const char* bmp,unsigned repeats){
  unsigned w,h;auto decoded=image(bmp,w,h);unsigned n=w*h;
  FILE* f=std::fopen(capture,"rb");if(!f)std::exit(2);
  std::uint32_t head[6],want[6]={0x53424c31,1,w,h,repeats,n};read(f,head,sizeof head);need(!std::memcmp(head,want,sizeof head),"exactcaptureimage/repeat/schema");if(failures){std::fclose(f);return;}
  std::vector<uchar4> input(n),out(n),cpu(n),source(n),math(n);std::vector<float> outf(4*n),cpuf(4*n);
  read(f,input.data(),4*n);read(f,out.data(),4*n);read(f,cpu.data(),4*n);read(f,outf.data(),16*n);read(f,cpuf.data(),16*n);
  need(std::fgetc(f)==EOF&&!std::ferror(f),"exactcapturelength");need(std::fclose(f)==0,"captureclose");
  reference(source.data(),input.data(),w,h,4);independent(input.data(),math.data(),w,h);
  for(unsigned j=0;j<4*n;++j){
    unsigned char expected=((unsigned char*)math.data())[j],native=((unsigned char*)out.data())[j],ref=((unsigned char*)cpu.data())[j];
    need(((unsigned char*)input.data())[j]==((unsigned char*)decoded.data())[j],"ALLactualinputRGBA independentBMPdecodeincludingalpha");
    need(native==expected&&ref==expected,"ALLactualproduction+CPUbytes independentintegerconvolution/isqrt");
    need(native==((unsigned char*)source.data())[j]&&ref==((unsigned char*)source.data())[j],"ALLactualoriginalCPUbits");
    need(std::isfinite(outf[j])&&outf[j]==float(native),"ALLactualproductionfloatcomparisonarray");
    need(std::isfinite(cpuf[j])&&cpuf[j]==float(ref),"ALLactualCPUfloatcomparisonarray");
  }
  std::printf("ALLactualpixels=%u fields=%u input+output+CPU+twofloatarrays/source+integeroracle\n",n,20*n);
}
int main(int argc,char** argv){
  if(argc==1)fixtures();
  else if(argc==5&&!std::strcmp(argv[1],"--check"))actual(argv[2],argv[3],std::strtoul(argv[4],nullptr,10));
  else if(argc==2&&!std::strcmp(argv[1],"--bad-geometry")){uchar4 x{};sobel_filter(&x,&x,0,1);return 2;}
  else return 2;
  std::printf("%s checks=%llu failures=%llu\n",failures?"FAIL":"PASS",checks,failures);return failures?1:0;
}
