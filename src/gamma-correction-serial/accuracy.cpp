#define main gamma_benchmark_main
#include "main.cpp"
#undef main
#include "source_fractal.hpp" // byte-exact original, not production fractal_pixel
#include <stdexcept>
#include <string>

static uint64_t checks=0;
static void require(bool ok,const char *what) {
  ++checks;if(!ok) throw std::runtime_error(what);
}
static void read_actual(FILE *f,void *p,size_t bytes) {
  require(fread(p,1,bytes,f)==bytes,"capture truncated");
}
static uint8_t source_gamma(ImgPixel pixel) {
  // Original OMP/CUDA source lambda expression, separately from production.
  float v=(0.3f*pixel.r+0.59f*pixel.g+0.11f*pixel.b)/255.f;
  uint8_t q=static_cast<uint8_t>(255.f*v*v);
  if(q>255) q=255;
  return q;
}
static void fixtures() {
  uint64_t color_differences=0;int max_difference=0;
  for(int c=0;c<256;++c) {
    ImgPixel p;p.set(c,c,c,7);gamma_pixel(p);
    int exact=c*c/255; // Independent rational gamma2, no FP implementation reuse.
    require(p.b==exact && p.g==exact && p.r==exact && p.a==exact,
            "all gray values exact rational gamma/truncation/all channels");
  }
  // Exhaust ALL16,777,216 RGB values. Decimal luminance S/100 gives ideal
  // gamma S²/2550000. Positive FP32 operations have a conservative gamma20
  // forward bound (u=2^-24); compare quantized intervals, not relaxed native
  // tolerances. Report every difference from ideal decimal quantization.
  const long double u=std::ldexp(1.L,-24),g20=20*u/(1-20*u);
  for(int r=0;r<256;++r) for(int g=0;g<256;++g) for(int b=0;b<256;++b) {
    ImgPixel p;p.set(b,g,r,77);gamma_pixel(p);
    int64_t s=30*r+59*g+11*b, numerator=s*s;
    int ideal=numerator/2550000;
    long double real=(long double)numerator/2550000;
    long double error=g20*std::max(1.L,real);
    int low=std::max(0,(int)floorl(real-error));
    int high=std::min(255,(int)floorl(real+error));
    require(p.b==p.g && p.g==p.r && p.r==p.a,"color->BGRA equal output layout");
    require(p.b>=low && p.b<=high,"independent quantization forward-error interval");
    int delta=abs((int)p.b-ideal);
    if(delta) ++color_differences;
    max_difference=std::max(max_difference,delta);
  }
  // Source helper real coordinates chosen to represent controlled c=0,-1,1,2.
  // Includes the <=4 escape boundary and escaping point's accumulated term.
  const int w=12000000,h=4000000,y=1736200;
  require(fabsl(fractal_pixel(w,h,7487200,y)-1000.L)<1e-10L,"zero orbit/max1000");
  require(fabsl(fractal_pixel(w,h,5487200,y)-500.L*(1+expl(-1.L)))<1e-10L,
          "known period-two orbit");
  require(fabsl(fractal_pixel(w,h,9487200,y)-(expl(-1.L)+expl(-2.L)+expl(-5.L)))<1e-10L,
          "known three-step escape and norm boundary");
  require(fabsl(fractal_pixel(w,h,11487200,y)-(expl(-2.L)+expl(-6.L)))<1e-10L,
          "known two-step escape");
  for(int width: {1,7,64}) for(int height: {1,5,33}) {
    ImgFractal original(width,height);
    for(int x: {0,width/2,width-1}) for(int yy: {0,height/2,height-1}) {
      double actual=fractal_pixel(width,height,x,yy),expected=original(x,yy);
      require(memcmp(&actual,&expected,8)==0,"bounded exact original fractal bits");
      require(std::isfinite(actual) && actual>=0 && actual<=1000,
              "finite/positive/bounded accumulated orbit");
    }
  }
  // OMP tail coverage and fresh-copy behavior on distinct asymmetric colors.
  std::vector<ImgPixel> pixels(257);std::vector<uint8_t> expected(257);
  for(int i=0;i<257;++i) {
    pixels[i].set(i%256,(3*i)%256,(7*i)%256,i%256);
    expected[i]=source_gamma(pixels[i]);
  }
  apply_gamma(pixels.data(),257);
  for(int i=0;i<257;++i) require(pixels[i].b==expected[i] && pixels[i].g==expected[i] &&
    pixels[i].r==expected[i] && pixels[i].a==expected[i],"guarded full OMP tail coverage");
  printf("fixtures PASS checks=%llu exhaustive_RGB=%u decimal_quantization_differences=%llu "
         "max_color_quantum_difference=%d gray_domain=exact256\n",
         (unsigned long long)checks,16777216U,(unsigned long long)color_differences,max_difference);
}

static void validate(const char *path) {
  FILE *f=fopen(path,"rb");require(f!=nullptr,"capture open");
  uint64_t h[5];read_actual(f,h,sizeof(h));
  require(h[0]==0x47414d4d41303031ULL && h[1]>0 && h[2]>0 &&
          h[1]<=INT32_MAX/h[2] && h[3]>0 && h[4]>0,"capture shape/domain");
  int width=h[1],height=h[2],n=width*height,repeat=h[4];
  size_t bytes=(size_t)n*4;
  std::vector<double> raw(n);std::vector<ImgPixel> input(n),reference(n),actual(n);
  read_actual(f,raw.data(),raw.size()*8);read_actual(f,input.data(),bytes);
  read_actual(f,reference.data(),bytes);read_actual(f,actual.data(),bytes);
  ImgFractal original(width,height);
  uint64_t histogram[256]={};
  double min_raw=1000,max_raw=0;
  for(int i=0;i<n;++i) {
    double expected_raw=original(i%width,i/width);
    require(memcmp(&raw[i],&expected_raw,8)==0,"every original fractal double bit");
    require(std::isfinite(raw[i]) && raw[i]>=0 && raw[i]<=1000,
            "every fractal accumulated domain/bounds");
    min_raw=std::min(min_raw,raw[i]);max_raw=std::max(max_raw,raw[i]);
    double clamped=expected_raw;
    if(clamped<0) clamped=0;
    if(clamped>255) clamped=255;
    uint8_t c=clamped;
    require(input[i].b==c && input[i].g==c && input[i].r==c && input[i].a==c,
            "every source clamp/truncation/BGRA input field");
    // Mathematical clamp and floor are separate from the source cast path.
    int math_input=(int)floorl(std::min(255.L,std::max(0.L,(long double)raw[i])));
    require(c==math_input,"independent every input quantization");
    ++histogram[c];
    uint8_t source=source_gamma(input[i]);
    require(reference[i].b==source && reference[i].g==source &&
            reference[i].r==source && reference[i].a==source,"all native source reference fields");
    require(actual[i].b==source && actual[i].g==source &&
            actual[i].r==source && actual[i].a==source,"all actual output/sourceCPU fields");
    // For grayscale c, decimal luminance equals c; gamma2*255=c²/255.
    // For interior c, distance to next integer >=1/255, much greater than
    // FP32 gamma20 bound;0 and255 endpoints checked explicitly in fixtures.
    int exact=math_input*math_input/255;
    require(actual[i].b==exact && actual[i].g==exact && actual[i].r==exact && actual[i].a==exact,
            "independent exact rational gamma of every actual output channel");
  }
  uint64_t sum=0;for(auto count:histogram) sum+=count;
  require(sum==(uint64_t)n,"all-pixel histogram conservation");
  for(int rep=0;rep<repeat;++rep) {
    uint64_t ledger[4];read_actual(f,ledger,sizeof(ledger));
    require(ledger[0]==(uint64_t)rep && ledger[1]==bytes && ledger[2]==bytes && ledger[3]==0,
            "complete physical fresh-copy/output full-bit comparison ledger");
  }
  uint64_t native;read_actual(f,&native,8);require(native==1,"actual native PASS");
  require(fgetc(f)==EOF && !ferror(f),"capture complete EOF");fclose(f);
  printf("full PASS width=%d height=%d pixels=%d calls=%d actual_output_channels=%llu "
         "fresh_input_channels=%llu source_fractal_doubles=%d checks=%llu "
         "raw_min=%.17g raw_max=%.17g source_bits=exact gamma_math=exact_rational "
         "all_actual_frames=full_bit_compared_before_lossless_dedup\n",width,height,n,repeat,
         (unsigned long long)n*4*repeat,(unsigned long long)n*4*repeat,n,
         (unsigned long long)checks,min_raw,max_raw);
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
