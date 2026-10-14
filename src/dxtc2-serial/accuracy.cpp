// Separate source body and mathematical diagnostics; never production codec.
#define main dxtc_driver_main
#include "main.cpp"
#undef main
#include "source_cpu.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdint>

static size_t checks;
static long double worst;
static void require(bool ok,const char* what) {
  ++checks;
  if (!ok) {fprintf(stderr,"ACCURACY FAIL %s check=%zu\n",what,checks);exit(1);}
}
static void near(long double a,long double b,const char* label,long double tol=1e-3L) {
  long double err=fabsl(a-b)/std::max(1.L,fabsl(b));
  worst=std::max(worst,err);
  require(std::isfinite(a)&&std::isfinite(b)&&err<=tol,label);
}

// Format-level integer decoder, independent of production bitfields/unions.
static void decode(uint lo,uint indices,int out[16][4]) {
  unsigned short a=lo&65535,b=lo>>16;
  int palette[4][4];
  for (int e=0;e<2;++e) {
    unsigned v=e?b:a;
    int r=v/2048,g=v/32%64,blue=v%32;
    palette[e][0]=r*8+r/4;
    palette[e][1]=g*4+g/16;
    palette[e][2]=blue*8+blue/4;
    palette[e][3]=255;
  }
  for (int c=0;c<3;++c) {
    palette[2][c]=a>b?(2*palette[0][c]+palette[1][c])/3:(palette[0][c]+palette[1][c])/2;
    palette[3][c]=a>b?(palette[0][c]+2*palette[1][c])/3:0;
  }
  palette[2][3]=255;palette[3][3]=a>b?255:0;
  for (int i=0;i<16;++i) {
    unsigned index=indices%4;indices/=4;
    for (int c=0;c<4;++c) out[i][c]=palette[index][c];
  }
}
static uint64_t decoded_error(const uint a[2],const uint b[2]) {
  int x[16][4],y[16][4];decode(a[0],a[1],x);decode(b[0],b[1],y);
  uint64_t sum=0;
  for (int i=0;i<16;++i) for (int c=0;c<3;++c) {int diff=x[i][c]-y[i][c];sum+=diff*diff;}
  return sum;
}
static void check_decoder(const uint words[2]) {
  BlockDXT1 block;memcpy(&block,words,8);
  Color32 actual[16];block.decompress(actual);
  int expected[16][4];decode(words[0],words[1],expected);
  for (int i=0;i<16;++i) {
    require(actual[i].r==expected[i][0],"independent decode red");
    require(actual[i].g==expected[i][1],"independent decode green");
    require(actual[i].b==expected[i][2],"independent decode blue");
    require(actual[i].a==expected[i][3],"independent decode alpha");
  }
}
static unsigned quant(float x,unsigned grid) {
  float scaled=fminf(1.f,fmaxf(0.f,x))*grid;
  unsigned base=(unsigned)floorf(scaled);
  float fraction=scaled-base;
  return base+(fraction>.5f || (fraction==.5f && (base&1)));
}
static void known() {
  for (unsigned i=0;i<65536;++i) {
    uint words[2]={i|((65535-i)<<16),0xe4e4e4e4};check_decoder(words);
    float v=float(i)/65536.f;
    ushort packed;
    roundAndExpand({v,v,v,0.f},&packed);
    require(packed==((quant(v,31)<<11)|(quant(v,63)<<5)|quant(v,31)),"exhaustive quantized input grid");
  }
  ushort packed;roundAndExpand({.5f,.5f,.5f,0.f},&packed);
  require(packed==0x8410,"known ties-to-even .5 RGB565");
  roundAndExpand({-1.f,2.f,NAN,0.f},&packed);
  require(packed==0x07e0,"source NaN/clamp semantics");
  uint palette4[2]={0x001ff800,0xe4e4e4e4};int rgba[16][4];decode(palette4[0],palette4[1],rgba);
  require(rgba[0][0]==255&&rgba[0][2]==0&&rgba[2][0]==170&&rgba[2][2]==85,"known4palette");
  uint palette3[2]={0xf800001f,0xe4e4e4e4};decode(palette3[0],palette3[1],rgba);
  require(rgba[2][0]==127&&rgba[2][2]==127&&rgba[3][3]==0,"known3palette transparency");
  float covariance[6]={1,2,3,4,6,9};float4 axis=firstEigenVector(covariance);
  near(axis.x,1.L/3,"rank1 PCA x");near(axis.y,2.L/3,"rank1 PCA y");near(axis.z,1.L,"rank1 PCA z");
  float diagonal[6]={1,0,0,2,0,3};axis=firstEigenVector(diagonal);
  near(axis.x,powl(1.L/3,8),"exact8step diagonal PCA x",1e-6L);
  near(axis.y,powl(2.L/3,8),"exact8step diagonal PCA y",1e-6L);
  float zero[6]={0};axis=firstEigenVector(zero);
  require(!isfinite(axis.x),"constant block source PCA NaN (no shortcut)");
  float errors[64];int indices[64];
  for (int i=0;i<64;++i) errors[i]=1.f;
  errors[1]=errors[32]=-1.f;
  require(findMinError(errors,indices)==32,"reduction tie priority is not lowest lane");
  uint output[2]={0,0};int ranks[16];
  for (int i=0;i<16;++i) ranks[i]=15-i;
  saveBlockDXT1(0x1234,0x4321,0xe4e4e4e4,ranks,output,0);
  require(output[0]==0x43211234&&output[1]==0x1b1b1b1b,"independent endian/selector packing");
  saveBlockDXT1(0x1234,0x1234,0xffffffff,ranks,output,0);
  require(output[0]==0x12341234&&output[1]==0,"equal endpoint selector reset");
}

static void permutations_math(uint actual[1024]) {
  uint expected[1024];int n=0;
  for (int i=15;i>=0;--i) for (int j=i?16:15;j>=i;--j) {
    uint word=0;
    for (int p=0;p<16;++p) word|=uint(p<i?0:p<j?2:1)<<(2*p);
    expected[n++]=word;
  }
  require(n==151,"3-color enumeration cardinality");
  for (int i=0;i<9;++i) expected[n++]=0x000aa555;
  for (int i=15;i>=0;--i) for (int j=i?16:15;j>=i;--j)
    for (int k=j?16:15;k>=j;--k) if (k>j) {
      uint word=0;
      for (int p=0;p<16;++p) word|=uint(p<i?0:p<j?2:p<k?3:1)<<(2*p);
      expected[n++]=word;
    }
  require(n==975,"4-color enumeration cardinality");
  for (int i=0;i<49;++i) expected[n++]=0x00aaff55;
  require(n==1024,"complete permutation shape");
  for (int i=0;i<1024;++i) require(actual[i]==expected[i],"independent every permutation/order");
}

static void evaluation_math(const uint* table) {
  float4 colors[16];float4 sums[16];float scratch[96];int ranks[16];uint pixels[16];
  for (int i=0;i<16;++i) pixels[i]=uint(i*13)|uint((i*29+17)%256)<<8|uint((i*7+91)%256)<<16;
  loadColorBlock(pixels,colors,sums,ranks,scratch,0);
  long double mean[3]={0,0,0},cov[6]={0,0,0,0,0,0};
  for (int i=0;i<16;++i) for (int c=0;c<3;++c) mean[c]+=(long double)((pixels[i]>>(8*c))&255)/255/16;
  for (int i=0;i<16;++i) {
    long double x=((pixels[i]&255)/255.L)-mean[0],y=(((pixels[i]>>8)&255)/255.L)-mean[1],z=(((pixels[i]>>16)&255)/255.L)-mean[2];
    cov[0]+=x*x;cov[1]+=x*y;cov[2]+=x*z;cov[3]+=y*y;cov[4]+=y*z;cov[5]+=z*z;
  }
  for (int c=0;c<6;++c) near(scratch[c],cov[c],"independent PCA covariance");
  // Independent count-coefficient normal equations. Preserve the SOURCE's
  // unusual3-color packed products, not a silently corrected generic codec.
  for (int mode=3;mode<=4;++mode) for (int index=3;index<151;index+=7) {
    uint permutation=table[index];int counts[4]={0};long double ax[3]={0},total[3]={0};
    for (int i=0;i<16;++i) {
      int bits=(permutation>>(2*i))&3;++counts[bits];
      const int alpha4[4]={9,0,6,3},alpha3[4]={4,0,2,2};
      int weight=mode==4?alpha4[bits]:alpha3[bits];
      float components[3]={colors[i].x,colors[i].y,colors[i].z};
      for (int c=0;c<3;++c) {ax[c]+=weight*(long double)components[c];total[c]+=components[c];}
    }
    long double aa=mode==4?9*counts[0]+4*counts[2]+counts[3]:4*counts[0]+4*counts[2]+counts[3];
    long double bb=mode==4?9*counts[1]+counts[2]+4*counts[3]:4*counts[1]+counts[2]+4*counts[3];
    long double ab=mode==4?2*(counts[2]+counts[3]):counts[2]+counts[3];
    long double determinant=aa*bb-ab*ab;
    if (determinant==0) continue; // diagnostic equation undefined, source still evaluates it
    int weight=mode==4?9:4;
    const float al4[4]={9,0,6,3},al3[4]={4,0,2,2};
    const int pr4[4]={0x090000,0x000900,0x040102,0x010402},pr3[4]={0x040000,0x000400,0x040101,0x010401};
    ushort a,b;float error=evalPermutation(colors,permutation,&a,&b,sums[0],mode==4?al4:al3,mode==4?pr4:pr3,float(weight));
    long double objective=0;
    for (int c=0;c<3;++c) {
      long double bx=weight*total[c]-ax[c];
      long double x=(ax[c]*bb-bx*ab)/determinant,y=(bx*aa-ax[c]*ab)/determinant;
      int grid=c==1?63:31;
      auto nearest=[](long double v) {long double f=floorl(v),r=v-f;return (unsigned)(f+(r>.5L||(r==.5L&&fmodl(f,2.L)!=0)));};
      unsigned xi=nearest(std::max(0.L,std::min(1.L,x))*grid),yi=nearest(std::max(0.L,std::min(1.L,y))*grid);
      unsigned shift=c==0?11:c==1?5:0,mask=c==1?63:31;
      require(((a>>shift)&mask)==xi&&((b>>shift)&mask)==yi,"highprecision endpoint quantization");
      long double expansion=c==1?(long double)0.01583151765563f:(long double)0.03227752766457f;
      x=xi*expansion;y=yi*expansion;
      objective+=(aa*x*x+bb*y*y+2*(ab*x*y-x*ax[c]-y*bx))/weight;
    }
    near(error,objective,"independent full source evaluation equation");
  }
}

static void image(const std::string& prefix,const char* name,const uint* permutations,const char* record) {
  std::string ppm=prefix+"/"+name+"_std.ppm",dds=prefix+"/"+name+"_std.dds",ref=prefix+"/"+name+"_ref.dds";
  unsigned W,H;unsigned char* bytes=NULL;
  require(shrLoadPPM4ub(ppm.c_str(),&bytes,&W,&H),"primary image load");
  const size_t blocks=size_t(W/4)*(H/4);
  std::vector<uint> expected(blocks*2),actual(blocks*2),native(blocks*2),gold(blocks*2);
  FILE* f=fopen(ref.c_str(),"rb");require(f!=NULL,"primary DDS open");
  DDSHeader header;require(fread(&header,128,1,f)==1,"primary DDS header");
  require(fread(gold.data(),8,blocks,f)==blocks,"primary DDS payload");fclose(f);
  f=fopen(dds.c_str(),"rb");require(f!=NULL,"actual native artifact open");
  require(fread(&header,128,1,f)==1&&header.width==W&&header.height==H,"actual native DDS header");
  require(fread(native.data(),8,blocks,f)==blocks,"actual native DDS payload");fclose(f);
  uint64_t squared=0,input_squared=0;float source_metric=0;
  for (size_t bid=0;bid<blocks;++bid) {
    uint pixels[16];
    for (int i=0;i<16;++i) {
      size_t x=(bid%(W/4))*4+i%4,y=(bid/(W/4))*4+i/4;
      const unsigned char* p=bytes+(y*W+x)*4;
      pixels[i]=uint(p[0])|(uint(p[1])<<8)|(uint(p[2])<<16)|(uint(p[3])<<24);
    }
    compressBlock(pixels,permutations,actual.data()+bid*2,0);
    source_cpu::compress(pixels,permutations,expected.data()+bid*2);
    const unsigned char* a=(const unsigned char*)(actual.data()+bid*2);
    const unsigned char* b=(const unsigned char*)(expected.data()+bid*2);
    const unsigned char* n=(const unsigned char*)(native.data()+bid*2);
    for (int i=0;i<8;++i) {
      require(a[i]==b[i],"actual source CPU every compressed byte");
      require(n[i]==b[i],"actual saved native every compressed byte");
    }
    check_decoder(actual.data()+bid*2);check_decoder(gold.data()+bid*2);
    int sse=compareBlock((const BlockDXT1*)(actual.data()+bid*2),(const BlockDXT1*)(gold.data()+bid*2));
    uint64_t independent=decoded_error(actual.data()+bid*2,gold.data()+bid*2);
    require((uint64_t)sse==independent,"independent every block RGB error");
    squared+=independent;source_metric+=sse;
    int decoded[16][4];decode(actual[bid*2],actual[bid*2+1],decoded);
    for (int i=0;i<16;++i) for (int c=0;c<3;++c) {
      int diff=int((pixels[i]>>(8*c))&255)-decoded[i][c];input_squared+=diff*diff;
    }
  }
  source_metric/=W*H*3;
  require(isfinite(source_metric)&&source_metric<=ERROR_THRESHOLD,"unchanged native full-image metric bound");
  near(source_metric,(long double)squared/(W*H*3),"independent metric normalization",1e-6L);
  if (record) {
    std::string path=std::string(record)+"/"+name+".source-payload";
    f=fopen(path.c_str(),"wb");require(f!=NULL,"source oracle artifact open");
    require(fwrite(expected.data(),8,blocks,f)==blocks,"source oracle artifact write");fclose(f);
  }
  printf("FULL IMAGE SOURCE/MATH %s blocks=%zu bytes=%zu exact raw_rgb_SSE=%llu native_FP32_metric=%.9g input_MSE=%.9Lg PASS\n",
    name,blocks,blocks*8,(unsigned long long)squared,source_metric,(long double)input_squared/(W*H*3));
  free(bytes);
}
int main(int argc,char** argv) {
  static_assert(sizeof(BlockDXT1)==8&&sizeof(DDSHeader)==128,"source DDS ABI");
  uint table[1024];computePermutations(table);
  known();permutations_math(table);evaluation_math(table);
  uint seed=0x13579bdf;
  for (int k=0;k<64;++k) {
    uint pixels[16],a[2],b[2];
    for (int i=0;i<16;++i) {
      seed=seed*1664525u+1013904223u;
      pixels[i]=k<4?uint(k==0?0:k==1?0xffffff:k==2?0xff0000:0x808080):(seed&0xffffff);
    }
    compressBlock(pixels,table,a,0);source_cpu::compress(pixels,table,b);
    if (k==0) require(a[0]==0&&a[1]==0,"known black block exact output");
    require(a[0]==b[0]&&a[1]==b[1],"known/constant/random full source block");check_decoder(a);
  }
  // Guarded nonzero logical group offsets and launch-tail counts. Source
  // standard512^2 has fewer than18432 blocks, so exercise that offset directly.
  const int offset=18432,tail=3;
  std::vector<uint> offset_pixels(size_t(offset+tail)*16,0),offset_result(size_t(offset+tail)*2,0xdeadbeef);
  for (int b=0;b<tail;++b) {
    for (int i=0;i<16;++i) offset_pixels[size_t(offset+b)*16+i]=(i*19+b*51)*0x010101u;
    uint expected[2];source_cpu::compress(offset_pixels.data()+size_t(offset+b)*16,table,expected);
    compressBlock(offset_pixels.data(),table,offset_result.data(),offset+b);
    require(offset_result[(offset+b)*2]==expected[0]&&offset_result[(offset+b)*2+1]==expected[1],"full logical launch offset/tail");
  }
  for (int i=0;i<offset*2;++i) require(offset_result[i]==0xdeadbeef,"launch output guard");
  const std::string prefix=argc>1?argv[1]:"data";
  image(prefix,"lena",table,argc>2?argv[2]:NULL);
  image(prefix,"teapot512",table,argc>2?argv[2]:NULL);
  printf("ACCURACY PASS checks=%zu worst_scaled=%.10Lg\n",checks,worst);
}
