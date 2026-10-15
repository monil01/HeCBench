#define main colorwheel_benchmark_main
#include "main.cpp"
#undef main
#include <stdexcept>
#include <string>

namespace SourceCPU {
// Color encoding of flow vectors
// adapted from the color circle idea described at
//   http://members.shaw.ca/quadibloc/other/colint.htm
//
// Daniel Scharstein, 4/2007

#define RY  15
#define YG  6
#define GC  4
#define CB  11
#define BM  13
#define MR  6
#define MAXCOLS  (RY + YG + GC + CB + BM + MR)
typedef unsigned char uchar;

void setcols(int cw[MAXCOLS][3], int r, int g, int b, int k)
{
  cw[k][0] = r;
  cw[k][1] = g;
  cw[k][2] = b;
}

void computeColor(float fx, float fy, uchar *pix)
{
  int cw[MAXCOLS][3];  // color wheel

  // relative lengths of color transitions:
  // these are chosen based on perceptual similarity
  // (e.g. one can distinguish more shades between red and yellow 
  //  than between yellow and green)
  int i;
  int k = 0;
  for (i = 0; i < RY; i++) setcols(cw, 255,     255*i/RY,   0,       k++);
  for (i = 0; i < YG; i++) setcols(cw, 255-255*i/YG, 255,     0,     k++);
  for (i = 0; i < GC; i++) setcols(cw, 0,       255,     255*i/GC,   k++);
  for (i = 0; i < CB; i++) setcols(cw, 0,       255-255*i/CB, 255,   k++);
  for (i = 0; i < BM; i++) setcols(cw, 255*i/BM,     0,     255,     k++);
  for (i = 0; i < MR; i++) setcols(cw, 255,     0,     255-255*i/MR, k++);

  float rad = sqrtf(fx * fx + fy * fy);
  float a = atan2f(-fy, -fx) / (float)M_PI;
  float fk = (a + 1.f) / 2.f * (MAXCOLS-1);
  int k0 = (int)fk;
  int k1 = (k0 + 1) % MAXCOLS;
  float f = fk - k0;
  for (int b = 0; b < 3; b++) {
    float col0 = cw[k0][b] / 255.f;
    float col1 = cw[k1][b] / 255.f;
    float col = (1.f - f) * col0 + f * col1;
    if (rad <= 1)
      col = 1.f - rad * (1.f - col); // increase saturation with radius
    else
      col *= .75f; // out of range
    pix[2 - b] = (int)(255.f * col);
  }
}

}

static uint64_t checks=0,math_differences=0,ideal_branch_differences=0;
static int max_math_error=0,max_ideal_circle_error=0;
static void require(bool ok,const char *what) {
  ++checks;if(!ok) throw std::runtime_error(what);
}
static void read_actual(FILE *f,void *p,size_t bytes) {
  require(fread(p,1,bytes,f)==bytes,"truncated capture");
}
// Independent rational endpoints: falling ramps use ceil(255*(L-i)/L),
// not the production floor-subtraction loops or an authored wheel cache.
static int knot(int index,int rgb) {
  require(index>=0 && index<55 && rgb>=0 && rgb<3,"mathematical wheel index/domain");
  const int lengths[]={15,6,4,11,13,6};
  int segment=0;
  while(index>=lengths[segment]) {index-=lengths[segment];++segment;}
  int length=lengths[segment];
  int rising=255*index/length;
  int falling=(255*(length-index)+length-1)/length;
  switch(segment) {
    case 0:return rgb==0?255:rgb==1?rising:0;
    case 1:return rgb==0?falling:rgb==1?255:0;
    case 2:return rgb==0?0:rgb==1?255:rising;
    case 3:return rgb==0?0:rgb==1?falling:255;
    case 4:return rgb==0?rising:rgb==1?0:255;
    default:return rgb==0?255:rgb==1?0:falling;
  }
}
static float math_coordinate(int index,int half,float range,float truerange) {
  // Exact-enough wide operations with explicit FP32 RNE at EACH source stage,
  // not algebraic cancellation of range/truerange in production.
  float ratio=(long double)index/half;
  float scaled=(long double)ratio*range;
  float shifted=(long double)scaled-range;
  return (long double)shifted/truerange;
}
static float rounded_radius(float x,float y) {
  float xx=(long double)x*x,yy=(long double)y*y;
  float sum=(long double)xx+yy;
  return sqrtl((long double)sum);
}
static void mathematical_color(float x,float y,int out[3],bool typed_radius) {
  const long double pi=acosl(-1.L);
  long double theta=atan2l((long double)y,(long double)x);
  // Independent quadrant/orientation derivation, not atan2(-y,-x)/FP32pi.
  bool upper=(y>0 || (y==0 && !std::signbit(y)));
  long double position=upper?27*theta/pi:54+27*theta/pi;
  if(position<0) position=0;
  if(position>54) position=54;
  int k=(int)floorl(position),next=(k+1)%55;
  long double fraction=position-k;
  long double radius=typed_radius?(long double)rounded_radius(x,y):
                                  hypotl((long double)x,(long double)y);
  for(int rgb=0;rgb<3;++rgb) {
    long double a=knot(k,rgb),b=knot(next,rgb);
    long double value=a+fraction*(b-a);
    if(radius<=1) value=255-radius*(255-value);
    else value=value*3/4;
    int quantized=(int)floorl(value);
    require(quantized>=0 && quantized<=255,"independent BGR output domain");
    out[2-rgb]=quantized;
  }
}
static void verify_math(float x,float y,const uchar actual[3],bool enforce=true) {
  int expected[3],ideal[3];mathematical_color(x,y,expected,true);
  mathematical_color(x,y,ideal,false);
  bool branch=((long double)rounded_radius(x,y)<=1)!=(hypotl((long double)x,y)<=1);
  if(branch) ++ideal_branch_differences;
  for(int c=0;c<3;++c) {
    int error=abs((int)actual[c]-expected[c]);
    max_math_error=std::max(max_math_error,error);
    if(error) ++math_differences;
    if(enforce) require(error<=1,"independent typed-radius piecewise/angle/byte math");
    max_ideal_circle_error=std::max(max_ideal_circle_error,abs((int)actual[c]-ideal[c]));
  }
}
static void fixtures() {
  const int anchors[]={0,15,21,25,36,49,54};
  const int colors[][3]={{255,0,0},{255,255,0},{0,255,0},{0,255,255},
                         {0,0,255},{255,0,255},{255,0,43}};
  for(int a=0;a<7;++a) for(int rgb=0;rgb<3;++rgb)
    require(knot(anchors[a],rgb)==colors[a][rgb],"known wheel transition anchor");
  // Every wheel entry validated against exact integer piecewise source ramp.
  for(int i=0;i<55;++i) for(int rgb=0;rgb<3;++rgb) {
    int independent=knot(i,rgb),expected=0;
    if(i<15) expected=rgb==0?255:rgb==1?255*i/15:0;
    else if(i<21) expected=rgb==0?255-255*(i-15)/6:rgb==1?255:0;
    else if(i<25) expected=rgb==0?0:rgb==1?255:255*(i-21)/4;
    else if(i<36) expected=rgb==0?0:rgb==1?255-255*(i-25)/11:255;
    else if(i<49) expected=rgb==0?255*(i-36)/13:rgb==1?0:255;
    else expected=rgb==0?255:rgb==1?0:255-255*(i-49)/6;
    require(independent==expected,"all rational floor/ceil knots");
  }
  for(int ix=-128;ix<=128;++ix) for(int iy=-128;iy<=128;++iy) {
    float x=ix/64.f,y=iy/64.f;uchar actual[3],source[3];
    computeColor(x,y,actual);SourceCPU::computeColor(x,y,source);
    require(memcmp(actual,source,3)==0,"fixture original source bits");
    verify_math(x,y,actual);
  }
  const float tiny=std::numeric_limits<float>::denorm_min();
  const float values[]={-1.f,-0.f,0.f,tiny,-tiny,1.f,std::nextafter(1.f,0.f),
                        std::nextafter(1.f,2.f),0.6f,0.8f};
  for(float x:values) for(float y:values) {
    uchar actual[3];computeColor(x,y,actual);verify_math(x,y,actual);
  }
  uchar origin[3];computeColor(0,0,origin);
  require(origin[0]==255 && origin[1]==255 && origin[2]==255,"zero radius is white before axes override");
  uchar red[3];computeColor(1.f,0.f,red);
  require(red[0]==0 && red[1]==0 && red[2]==255,"positive x signed-zero red anchor");
  uchar outside[3];computeColor(2.f,0.f,outside);
  require(outside[0]==0 && outside[1]==0 && outside[2]==191,"outside radius exact3/4 truncation");
  for(int size: {2,3,15,16,17,33}) {
    std::vector<uchar> a((size_t)size*size*3,0);
    render(10,size,1.04f*10,a.data());
    int half=size/2;
    for(int y=0;y<size;++y) for(int x=0;x<size;++x) {
      size_t index=((size_t)y*size+x)*3;
      if(x==half || y==half)
        require(a[index]==0 && a[index+1]==0 && a[index+2]==0,"all black axes/odd size boundary");
      else {
        float fx=(float)x/(float)half*(1.04f*10)-1.04f*10;
        float fy=(float)y/(float)half*(1.04f*10)-1.04f*10;
        verify_math(fx/10,fy/10,a.data()+index);
      }
    }
  }
  printf("fixtures PASS checks=%llu source_math_byte_differences=%llu max_math_error=%d "
         "ideal_unrounded_radius_branch_differences=%llu ideal_circle_max_error=%d\n",
         (unsigned long long)checks,(unsigned long long)math_differences,max_math_error,
         (unsigned long long)ideal_branch_differences,max_ideal_circle_error);
}
static void validate(const char *path) {
  FILE *f=fopen(path,"rb");require(f!=nullptr,"capture open");
  uint64_t h[3];read_actual(f,h,sizeof(h));float truerange,range;
  read_actual(f,&truerange,4);read_actual(f,&range,4);
  require(h[0]==0x434f4c4f52303031ULL && h[1]>1 && h[1]<=46340 && h[2]>0 &&
          h[2]<=INT32_MAX && std::isfinite(truerange) && truerange!=0,"capture header/domain");
  const int size=h[1],repeat=h[2],half=size/2;
  const size_t bytes=(size_t)size*size*3;
  float source_range=1.04f*truerange;
  float math_range=(long double)(float)(26.L/25)*truerange;
  require(memcmp(&range,&source_range,4)==0 && memcmp(&range,&math_range,4)==0,
          "independent rounded source range");
  std::vector<uchar> gold(bytes),actual(bytes);
  read_actual(f,gold.data(),bytes);read_actual(f,actual.data(),bytes);
  uint64_t axes=0,inside=0,outside=0;
  for(int y=0;y<size;++y) for(int x=0;x<size;++x) {
    size_t index=((size_t)y*size+x)*3;
    if(x==half || y==half) {
      ++axes;
      for(int c=0;c<3;++c) require(gold[index+c]==0 && actual[index+c]==0,"every actual/source black axis byte");
      continue;
    }
    float fx=(float)x/(float)half*range-range;
    float fy=(float)y/(float)half*range-range;
    float sx=fx/truerange,sy=fy/truerange;
    float mx=math_coordinate(x,half,range,truerange),my=math_coordinate(y,half,range,truerange);
    require(memcmp(&sx,&mx,4)==0 && memcmp(&sy,&my,4)==0,"independent FP32 coordinate stages");
    uchar source[3];SourceCPU::computeColor(sx,sy,source);
    for(int c=0;c<3;++c)
      require(actual[index+c]==source[c] && gold[index+c]==source[c],"all actual/sourceCPU BGR bits");
    verify_math(mx,my,actual.data()+index);
    if(rounded_radius(mx,my)<=1) ++inside;else ++outside;
  }
  require(axes==(uint64_t)2*size-1 && axes+inside+outside==(uint64_t)size*size,
          "axis/radius-domain conservation");
  for(int rep=0;rep<repeat;++rep) {
    uint64_t ledger[3];read_actual(f,ledger,sizeof(ledger));
    require(ledger[0]==(uint64_t)rep && ledger[1]==bytes && ledger[2]==0,
            "all actual output fields full-compared before lossless dedup");
  }
  uint64_t footer[2];read_actual(f,footer,sizeof(footer));
  require(footer[0]==1 && footer[1]==0,"actual native initialized result PASS");
  require(fgetc(f)==EOF && !ferror(f),"complete capture EOF");fclose(f);
  printf("full PASS size=%d calls=%d pixels=%llu actual_output_bytes=%llu source_bits=exact "
         "typed_radius_math_max_byte_error=%d math_differing_bytes=%llu axes=%llu inside=%llu outside=%llu "
         "ideal_unrounded_radius_branch_differences=%llu ideal_circle_max_byte_error=%d checks=%llu "
         "all_actual_frames=full_bit_compared_before_lossless_dedup\n",size,repeat,
         (unsigned long long)size*size,(unsigned long long)bytes*repeat,max_math_error,
         (unsigned long long)math_differences,(unsigned long long)axes,(unsigned long long)inside,
         (unsigned long long)outside,(unsigned long long)ideal_branch_differences,
         max_ideal_circle_error,(unsigned long long)checks);
}
int main(int argc,char **argv) {
  try {
    if(argc==2 && std::string(argv[1])=="--fixtures") {fixtures();return 0;}
    if(argc==3 && std::string(argv[1])=="--validate") {validate(argv[2]);return 0;}
    fprintf(stderr,"Usage: accuracy --fixtures | --validate CAPTURE\n");return 1;
  } catch(const std::exception &e) {
    fprintf(stderr,"accuracy FAIL: %s checks=%llu\n",e.what(),(unsigned long long)checks);return 3;
  }
}
