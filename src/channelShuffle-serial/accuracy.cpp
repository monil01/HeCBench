#include "kernel.h"
#include "reference.h"
#include "capture.h"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static unsigned long long checks=0;
static bool check(bool value,const char* label) {
  ++checks;
  if(!value) fprintf(stderr,"FAIL %s at check %llu\n",label,checks);
  return value;
}
static uint32_t word(float f) { uint32_t u; memcpy(&u,&f,4); return u; }
static unsigned log2int(uint32_t a) {
  unsigned e=0;
  if(a>>16) {a>>=16;e+=16;}
  if(a>>8) {a>>=8;e+=8;}
  if(a>>4) {a>>=4;e+=4;}
  if(a>>2) {a>>=2;e+=2;}
  if(a>>1) ++e;
  return e;
}
// Integer-only IEEE binary32 round-to-nearest/even; no host FP in this oracle.
static uint32_t integer_bits(uint32_t x) {
  if(!x) return 0;
  unsigned e=log2int(x);
  uint32_t m;
  if(e<=23) m=x<<(23-e);
  else {
    unsigned shift=e-23;
    uint32_t q=x>>shift,rem=x&((1u<<shift)-1),half=1u<<(shift-1);
    m=q+(rem>half || (rem==half && (q&1)));
    if(m==(1u<<24)) {m>>=1;++e;}
  }
  return ((e+127)<<23) | (m&0x7fffff);
}
static uint32_t ratio_bits(uint32_t numerator,uint32_t denominator) {
  if(!numerator) return 0;
  uint32_t a=(numerator&0x7fffff)|0x800000;
  uint32_t b=(denominator&0x7fffff)|0x800000;
  int e=int(numerator>>23)-int(denominator>>23);
  unsigned shift=23;
  if(a<b) {--e;++shift;}
  uint64_t scaled=uint64_t(a)<<shift;
  uint32_t m=scaled/b;
  uint64_t rem=scaled% b;
  m+=2*rem>b || (2*rem==b && (m&1));
  if(m==(1u<<24)) {m>>=1;++e;}
  return (uint32_t(e+127)<<23) | (m&0x7fffff);
}
static uint32_t input_bits(uint32_t i,uint32_t denominator) {
  return ratio_bits(integer_bits(i),denominator);
}
// Decode destination coordinates, undo group/within axes and reconstruct source.
static uint32_t source_index(uint32_t pos,const Field& f) {
  if(!f.kind) return pos;
  uint32_t spatial=f.w*f.h,channel,batch_site;
  if(f.kind==1) {channel=pos%f.c;batch_site=pos/f.c;}
  else {channel=(pos/spatial)%f.c;batch_site=pos/(spatial*f.c);}
  uint32_t group=channel%f.g,within=channel/f.g;
  uint32_t old=group*(f.c/f.g)+within;
  return f.kind==1 ? batch_site*f.c+old :
    (batch_site*f.c+old)*spatial+pos%spatial;
}
static uint32_t forward_index(uint32_t src,const Field& f) {
  if(!f.kind) return src;
  uint32_t spatial=f.w*f.h;
  uint32_t c=f.kind==1 ? src%f.c : (src/spatial)%f.c;
  uint32_t k=f.c/f.g;
  uint32_t out=(c%k)*f.g+c/k;
  return f.kind==1 ? (src/f.c)*f.c+out :
    ((src/(spatial*f.c))*f.c+out)*spatial+src%spatial;
}
static bool codec_fixture() {
  FILE* f=tmpfile();
  if(!check(f!=nullptr,"codec temporary file")) return false;
  uint32_t state=128;
  for(unsigned size=1;size<=128;++size) {
    uint32_t a[128],b[128];
    for(unsigned mode=0;mode<5;++mode) {
      for(unsigned i=0;i<size;++i) {
        state=1664525u*state+1013904223u;
        a[i]=mode==0?state:mode==1?0x80000000u:mode==2?i:
          mode==3?(i%2?0x7fc12345u:0xff800000u):(i/2);
      }
      rewind(f); uint64_t w=0,r=0;
      if(!check(field_block(f,a,size,true,w),"encode actual words")) {fclose(f);return false;}
      rewind(f);
      if(!check(field_block(f,b,size,false,r) && w==r && !memcmp(a,b,size*4),
                "lossless codec raw/random/NaN/signedzero/tails")) {fclose(f);return false;}
    }
  }
  fclose(f); return true;
}
static bool fixtures() {
  if(!codec_fixture()) return false;
  uint32_t denominators[]={32,512,1605632,205520896,1644167168,2147483647};
  uint32_t probes[]={0,1,2,31,65535,16777215,16777216,16777217,16777218,
                     33554431,33554432,33554433,1073741823,1644167167};
  for(uint32_t d:denominators) for(uint32_t i:probes) {
    if(!check(integer_bits(i)==word(float(i)),"software integer conversion")) return false;
    if(!check(input_bits(i,integer_bits(d))==word(float(i)/float(d)),"software FP32 quotient")) return false;
  }
  for(int n: {1,2,4}) for(int c: {2,4,6,32,128,512})
    for(int g: {1,2,4,8,16,32}) {
      if(c%g) continue;
      for(int spatial: {1,3,17,257}) {
        uint32_t count=n*c*spatial;
        std::vector<float> x(count),y(count),ref(count),inverse(count);
        // Unique indices <2^24 avoid standard input's plateaus hiding errors.
        for(uint32_t i=0;i<count;++i) x[i]=float(i);
        for(unsigned kind=1;kind<=2;++kind) {
          Field h={uint32_t(n),uint32_t(c),uint32_t(spatial),1,uint32_t(g),kind,count};
          memset(y.data(),0xff,count*4);
          long time=789;
          if(kind==1) {
            channel_shuffle_nhwc(x.data(),n,c,g,count,y.data(),time,3);
            ChannelShuffleNHWC_cpu(x.data(),n,c,g,count,ref.data(),time,3);
          } else {
            channel_shuffle_nchw(x.data(),n,c,g,count,y.data(),time,3);
            ChannelShuffleNCHW_cpu(x.data(),n,c,g,count,ref.data(),time,3);
          }
          if(!check(!memcmp(y.data(),ref.data(),count*4),"source CPU fixture full array")) return false;
          for(uint32_t src=0;src<count;++src) {
            uint32_t dst=forward_index(src,h);
            if(!check(dst<count && source_index(dst,h)==src && word(y[dst])==word(x[src]),
                      "independent forward axis map/bijection")) return false;
            inverse[src]=y[dst];
          }
          if(!check(!memcmp(x.data(),inverse.data(),count*4),"inverse exact full field")) return false;
          // A constant is invariant, including signed zero/NaN payloads.
          uint32_t payload=0x7fc12345;
          for(uint32_t i=0;i<count;++i) memcpy(x.data()+i,&payload,4);
          if(kind==1) channel_shuffle_nhwc_kernel(n*spatial,g,c/g,x.data(),y.data());
          else channel_shuffle_nchw_kernel(n,g,c/g,spatial,x.data(),y.data());
          if(!check(!memcmp(x.data(),y.data(),count*4),"constant NaN-payload transport")) return false;
          for(uint32_t i=0;i<count;++i) x[i]=float(i);
        }
      }
    }
  long t=0; float f=0;
  if(!check(!channel_shuffle_nhwc(&f,1,3,2,3,&f,t,1) &&
            !channel_shuffle_nchw(&f,1,3,2,3,&f,t,1),"invalid group rejected")) return false;
  return true;
}
static bool full(const char* path) {
  FILE* f=fopen(path,"rb");
  if(!check(f!=nullptr,"open actual capture")) return false;
  uint32_t header[4];
  if(!check(fread(header,1,16,f)==16 && header[0]==0x43534846 &&
            header[1]==1 && header[2]>0 && header[3]==36,"capture header")) {fclose(f);return false;}
  uint64_t bytes=16,words=0;
  for(uint32_t n=1;n<=64;n*=4) for(uint32_t c=32;c<=512;c*=4) {
    float* x=nullptr; float* source=nullptr;
    uint32_t width=0,height=0,group=0,count=0;
    for(uint32_t kind=0;kind<3;++kind) {
      Field h={};
      if(!field_header(f,h,false) || h.n!=n || h.c!=c || h.kind!=kind ||
         !h.w || !h.h || !h.g || c%h.g || uint64_t(n)*c*h.w*h.h!=h.count ||
         h.count>INT_MAX) {fprintf(stderr,"Invalid field header\n");free(x);free(source);fclose(f);return false;}
      bytes+=28;
      if(!kind) {
        width=h.w;height=h.h;group=h.g;count=h.count;
        x=static_cast<float*>(malloc(size_t(count)*4));
        source=static_cast<float*>(malloc(size_t(count)*4));
        if(!x || !source) {free(x);free(source);fclose(f);return false;}
      } else {
        if(h.w!=width || h.h!=height || h.g!=group || h.count!=count) {free(x);free(source);fclose(f);return false;}
        long t=0;
        if(kind==1) ChannelShuffleNHWC_cpu(x,n,c,group,count,source,t,1);
        else ChannelShuffleNCHW_cpu(x,n,c,group,count,source,t,1);
      }
      uint32_t denominator=integer_bits(count);
      for(uint32_t pos=0;pos<count;) {
        unsigned len=count-pos<128?count-pos:128;
        uint32_t a[128];
        if(!field_block(f,a,len,false,bytes)) {free(x);free(source);fclose(f);return false;}
        if(!kind) memcpy(x+pos,a,len*4);
        else if(!check(!memcmp(source+pos,a,len*4),"all actual vs literal source CPU")) {free(x);free(source);fclose(f);return false;}
        for(unsigned j=0;j<len;++j) {
          uint32_t index=source_index(pos+j,h);
          if(!check(index<count && forward_index(index,h)==pos+j,"whole actual inverse coordinate" ) ||
             !check(a[j]==input_bits(index,denominator),"whole actual independent FP32 rational math")) {
            fprintf(stderr,"N=%u C=%u kind=%u position=%u\n",n,c,kind,pos+j);
            free(x);free(source);fclose(f);return false;
          }
        }
        pos+=len; words+=len;
      }
      printf("Actual field N=%u C=%u kind=%u words=%u source/math PASS\n",n,c,kind,count);fflush(stdout);
    }
    free(x);free(source);
  }
  bool ok=check(fgetc(f)==EOF,"exact capture EOF");fclose(f);
  printf("Every actual word=%llu; decoded encoded bytes=%llu\n",
    static_cast<unsigned long long>(words),static_cast<unsigned long long>(bytes));
  return ok;
}
int main(int argc,char** argv) {
  if(argc>2) {fprintf(stderr,"Usage: %s [actual.capture]\n",argv[0]);return 1;}
  bool ok=argc==1?fixtures():full(argv[1]);
  printf("%s assertions=%llu\n",ok?"PASS":"FAIL",checks);
  return ok?0:2;
}
