// Tests only: inherited approximation templates are not newly authored.
#define ATAN2_KERNEL_ONLY
#include "../main.cpp"
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdint>
#include <string>
void source_reference_f(int,const float*,const float*,float*);
void source_reference_i(int,const float*,const float*,int*);
void source_reference_s(int,const float*,const float*,short*);
static void need(bool ok,const char *why){if(!ok){fprintf(stderr,"FAIL: %s\n",why);exit(1);}}
static float method_f(int degree,float y,float x) {
  switch(degree){case 3:return safe_atan2f<3>(y,x);case 5:return safe_atan2f<5>(y,x);case 7:return safe_atan2f<7>(y,x);case 9:return safe_atan2f<9>(y,x);case 11:return safe_atan2f<11>(y,x);case 13:return safe_atan2f<13>(y,x);default:return safe_atan2f<15>(y,x);}
}
static int method_i(int degree,float y,float x) {
  switch(degree){case 3:return unsafe_atan2i<3>(y,x);case 5:return unsafe_atan2i<5>(y,x);case 7:return unsafe_atan2i<7>(y,x);case 9:return unsafe_atan2i<9>(y,x);case 11:return unsafe_atan2i<11>(y,x);case 13:return unsafe_atan2i<13>(y,x);default:return unsafe_atan2i<15>(y,x);}
}
static short method_s(int degree,float y,float x) {
  switch(degree){case 3:return unsafe_atan2s<3>(y,x);case 5:return unsafe_atan2s<5>(y,x);case 7:return unsafe_atan2s<7>(y,x);default:return unsafe_atan2s<9>(y,x);}
}
static long double pi(){return acosl(-1.0L);}
struct Stats {
  long double f[7]={},i[7]={},s[4]={},sumf=0,sumi=0,sums=0;
  void point(float y,float x,float sum_f,int sum_i,short sum_s) {
    long double truth=atan2l((long double)y,(long double)x);
    const int degrees[7]={3,5,7,9,11,13,15};
    for(int k=0;k<7;++k){
      f[k]=std::max(f[k],fabsl((long double)method_f(degrees[k],y,x)-truth));
      i[k]=std::max(i[k],fabsl(remainderl((long double)method_i(degrees[k],y,x)-truth*(2147483648.0L/pi()),4294967296.0L)));
      if(k<4)s[k]=std::max(s[k],fabsl(remainderl((long double)method_s(degrees[k],y,x)-truth*(32768.0L/pi()),65536.0L)));
    }
    sumf=std::max(sumf,fabsl(sum_f-7*truth));
    sumi=std::max(sumi,fabsl(remainderl(sum_i-7*truth*(2147483648.0L/pi()),4294967296.0L)));
    sums=std::max(sums,fabsl(remainderl(sum_s-4*truth*(32768.0L/pi()),65536.0L)));
  }
  void print()const {
    printf("\"float_method_max_abs_radians\":[");for(int k=0;k<7;++k)printf("%s%.18Lg",k?",":"",f[k]);
    printf("],\"int_method_max_circular_units\":[");for(int k=0;k<7;++k)printf("%s%.18Lg",k?",":"",i[k]);
    printf("],\"short_method_max_circular_units\":[");for(int k=0;k<4;++k)printf("%s%.18Lg",k?",":"",s[k]);
    printf("],\"float_sum_max_abs_radians\":%.18Lg,\"int_sum_max_circular_units\":%.18Lg,\"short_sum_max_circular_units\":%.18Lg",sumf,sumi,sums);
  }
};
// Independent glibc TYPE_3 additive generator, not rand()/random().
struct InputRng {
  uint32_t word[31];int front=3,rear=0;uint64_t draws=0;
  InputRng(){word[0]=123;for(int k=1;k<31;++k)word[k]=(uint64_t)16807*word[k-1]%2147483647;for(int k=0;k<310;++k)next();draws=0;}
  uint32_t next(){word[front]+=word[rear];uint32_t r=word[front]>>1;front=(front+1)%31;rear=(rear+1)%31;++draws;return r;}
  float coordinate(){return next()/(float)2147483647+1.57f;}
};
static void compare(float y,float x) {
  float a,b;int c,d;short e,f;
  compute_f(1,&x,&y,&a);source_reference_f(1,&x,&y,&b);
  compute_i(1,&x,&y,&c);source_reference_i(1,&x,&y,&d);
  compute_s(1,&x,&y,&e);source_reference_s(1,&x,&y,&f);
  need(memcmp(&a,&b,4)==0 && c==d && e==f,"source CPU all three families");
}
static void fixtures() {
  need(sizeof(int)==4&&sizeof(short)==2&&sizeof(float)==4,"source ABI widths");
  need((short)65535==-1,"source short narrowing low16-bit ABI");
  need(fabsl(atan2l(1,1)-pi()/4)<1e-18L && fabsl(atan2l(1,-1)-3*pi()/4)<1e-18L,"independent known quadrants");
  // Dense angle samples, all quadrants, axis-adjacent and equal/opposite ratios.
  Stats stats;
  for(int k=0;k<8192;++k) {
    long double angle=-pi()+(k+.5L)*(2*pi()/8192);
    float x=cosl(angle),y=sinl(angle);compare(y,x);
    float f;int i;short s;compute_f(1,&x,&y,&f);compute_i(1,&x,&y,&i);compute_s(1,&x,&y,&s);stats.point(y,x,f,i,s);
    need(std::isfinite(f),"finite supported-domain approximations");
  }
  // Known diagonal: ratio zero, polynomial exactly zero, no approximation.
  need(safe_atan2f<3>(1,1)==(float)(pi()/4),"diagonal float exact");
  need(unsafe_atan2i<15>(1,1)==536870912,"diagonal int exact");
  need(unsafe_atan2s<9>(1,1)==8192,"diagonal short exact");
  const float values[4]={-1.f,-0.f,0.f,1.f};
  for(float y:values)for(float x:values) {
    if(x!=0 || y!=0)compare(y,x);
    for(int degree: {3,5,7,9,11,13,15}) {
      float v=method_f(degree,y,x);need(std::isfinite(v),"safe float signed-zero/origin finite");
      if(y==0)need(v==method_f(degree,0.f,x),"source ignores y negative-zero sign");
    }
  }
  need(std::isnan(unsafe_atan2f<3>(0,0)),"unsafe float origin is source NaN");
  need(std::isnan(safe_atan2f<3>(INFINITY,1)),"source infinity range limitation");
  need(std::isfinite(safe_atan2f<15>(std::numeric_limits<float>::max(),std::numeric_limits<float>::max())),"max diagonal source arithmetic");
  // Valid tiny/large finite scales preserve expected ratio; no infinity casts.
  for(float scale: {1e-30f,1.f,1e30f})for(float sign: {-1.f,1.f})compare(sign*scale,2*scale);
  // Tail/canary shapes around CUDA source lane width and zero-length API loops.
  for(int n: {0,1,2,255,256,257,513}) {
    std::vector<float>x(n+2,1),y(n+2,2),f(n+2,-123),rf(n+2,-123);
    std::vector<int>i(n+2,123),ri(n+2,123);std::vector<short>s(n+2,123),rs(n+2,123);
    compute_f(n,x.data(),y.data(),f.data());source_reference_f(n,x.data(),y.data(),rf.data());
    compute_i(n,x.data(),y.data(),i.data());source_reference_i(n,x.data(),y.data(),ri.data());
    compute_s(n,x.data(),y.data(),s.data());source_reference_s(n,x.data(),y.data(),rs.data());
    need(f==rf&&i==ri&&s==rs&&f[n]==-123&&i[n]==123&&s[n]==123,"tail and canary exact");
  }
  InputRng rng;srand(123);for(int k=0;k<2048;++k)need(rng.next()==(unsigned)rand(),"independent glibc raw stream");
  printf("{\"fixtures\":\"PASS\",\"dense_angles\":8192,\"source_signedzero_not_IEEE\":true,");stats.print();puts("}");
}
int main(int argc,char **argv) {
  if(argc==2&&strcmp(argv[1],"--fixtures")==0){fixtures();return 0;}
  if(argc!=4){fprintf(stderr,"usage: accuracy --fixtures | state-dir n repeat\n");return 2;}
  unsigned n=strtoul(argv[2],nullptr,10),repeat=strtoul(argv[3],nullptr,10);need(n&&repeat,"args");
  std::string path=std::string(argv[1])+"/state.bin";
  FILE *file=fopen(path.c_str(),"rb");need(file,"snapshot open");
  uint32_t h[6],expected[6]={0x41543231,1,n,repeat,4,2};need(fread(h,sizeof h,1,file)==1&&!memcmp(h,expected,sizeof h),"snapshot schema");
  std::vector<float>x(n),y(n),f(n),rf(n);std::vector<int>i(n),ri(n);std::vector<short>s(n),rs(n);
  void *fields[8]={x.data(),y.data(),f.data(),i.data(),s.data(),rf.data(),ri.data(),rs.data()};
  size_t width[8]={4,4,4,4,2,4,4,2};for(int k=0;k<8;++k)need(fread(fields[k],width[k],n,file)==n,"snapshot payload");
  need(fgetc(file)==EOF&&!ferror(file)&&fclose(file)==0,"snapshot exact bytes");
  InputRng rng;
  for(unsigned k=0;k<n;++k){float xx=rng.coordinate(),yy=rng.coordinate();need(!memcmp(&xx,&x[k],4)&&!memcmp(&yy,&y[k],4),"full independent input RNG bits");}
  need(rng.draws==2ULL*n,"full native RNG draws");
  // Compile exact original OMP reference routines separately, not production.
  std::vector<float>cf(n);std::vector<int>ci(n);std::vector<short>cs(n);
  source_reference_f(n,y.data(),x.data(),cf.data());source_reference_i(n,y.data(),x.data(),ci.data());source_reference_s(n,y.data(),x.data(),cs.data());
  need(!memcmp(f.data(),cf.data(),n*4)&&!memcmp(rf.data(),cf.data(),n*4),"full float source bits");
  need(i==ci&&ri==ci&&s==cs&&rs==cs,"full integer/short source values");
  Stats stats;
  for(unsigned k=0;k<n;++k){need(std::isfinite(f[k]),"all actual floats finite");stats.point(x[k],y[k],f[k],i[k],s[k]);}
  printf("{\"validation\":\"PASS\",\"n\":%u,\"repetitions_per_family\":%u,\"source_output_fields\":%llu,\"rng_raw_draws\":%llu,\"source_bit_exact\":true,\"truth_is_separate_error_measurement_not_native_RMSE\":true,",n,repeat,6ULL*n,2ULL*n);stats.print();puts("}");
}
