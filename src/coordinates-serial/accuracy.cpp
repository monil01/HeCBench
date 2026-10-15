#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <cfenv>
#include <vector>
#include <limits>
#include "functions.hpp"
void source_double(double,double,double,double,double*);
void source_float(float,float,float,float,float*);
static uint64_t checks=0;
static void ck(bool ok,const char*reason){++checks;if(!ok){std::fprintf(stderr,"FAIL %s at check=%llu\n",reason,(unsigned long long)checks);std::exit(1);}}
static uint64_t bits(double x){uint64_t u;std::memcpy(&u,&x,8);return u;}
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
// Independent glibc TYPE_3 additive recurrence with Park-Miller initialization.
// Not a second call to production rand(). 32-bit addition is defined modulo2^32.
struct RawRng {
 uint32_t s[344];uint64_t index=344;
 RawRng(){s[0]=123;for(unsigned i=1;i<31;++i)s[i]=(16807ULL*s[i-1])%2147483647ULL;
  for(unsigned i=31;i<34;++i)s[i]=s[i-31];
  for(unsigned i=34;i<344;++i)s[i]=s[i-31]+s[i-3];}
 uint32_t next(){uint32_t x=s[(index-31)%344]+s[(index-3)%344];s[index%344]=x;++index;return x>>1;}
};
struct Stats {long double max_x=0,max_y=0,max_stage=0;uint64_t bad_x=0,bad_y=0;double worst_x_lon=0,worst_x_lat=0,worst_y_lon=0,worst_y_lat=0;};
// Independent analytic source-model equirectangular projection. Do not replace
// circumference40000 by 2*pi*6371 or reverse the source origin-minus-location.
static void ideal(long double lon,long double lat,long double*out){
 const long double pi=acosl(-1.L),km=1000.L/9.L;
 out[0]=(90.L-lon)*km*cosl((lat+45.L)*pi/360.L);
 out[1]=(45.L-lat)*km;
}
static void inspect(double lon,double lat,double x,double y,bool fp32,Stats&s){
 long double real[2];ideal(lon,lat,real);
 ck(std::isfinite(x)&&std::isfinite(y),"finite output");
 long double ex=fabsl(x-real[0]),ey=fabsl(y-real[1]);
 if(ex>s.max_x){s.max_x=ex;s.worst_x_lon=lon;s.worst_x_lat=lat;}
 if(ey>s.max_y){s.max_y=ey;s.worst_y_lon=lon;s.worst_y_lat=lat;}
 if(!(ex<1e-3L))++s.bad_x;
 if(!(ey<1e-3L))++s.bad_y;
 // Independent prescribed-stage model: source float coordinate arithmetic,
 // double constants/product/angle and a long-double cosine rounded to double.
 // libm cos is not specified correctly rounded; test a 4binary64ULP envelope
 // for that transcendental, not fictitious bit-exact long-double/GPU parity.
 double dx=90-lon,dy=45-lat,mean=(lat+45)/2;
 if(fp32){dx=float(dx);dy=float(dy);mean=float(float(lat+45)/2.f);}
 const double k=double(40000.L)/360.,degree=double(acosl(-1.L))/180.;
 double product=double(dx*k),theta=double(mean*degree);
 double sx=double(product*double(cosl(static_cast<long double>(theta)))),sy=double(dy*k);
 if(fp32){sx=float(sx);sy=float(sy);}
 long double stage=fabsl(x-sx);if(stage>s.max_stage)s.max_stage=stage;
 if(fp32){ck(bits(float(x))==bits(float(sx))&&bits(float(y))==bits(float(sy)),"FP32 independently rounded source stages");}
 else{
  double ulp=std::nextafter(sx,std::numeric_limits<double>::infinity())-sx;
  ck(stage<=4*std::fabs(ulp)&&bits(y)==bits(sy),"FP64 staged cosine/rounding bound");
 }
}
static void fixtures(){
 RawRng rng;std::srand(123);for(unsigned i=0;i<100000;++i)ck(rng.next()==uint32_t(std::rand()),"independent libc raw RNG fixture");
 ck(bits(DEGREE_TO_RADIAN)==bits(double(acosl(-1.L))/180.),"source degree constant exactly derived");
 ck(bits(EARTH_CIRCUMFERENCE_KM_PER_DEGREE)==bits(40000./360.),"source circumference constant");
 ck(alignof(lonlat_2d<double>)==16&&sizeof(lonlat_2d<double>)==16&&sizeof(cartesian_2d<double>)==16,"FP64 layout");
 ck(alignof(lonlat_2d<float>)==8&&sizeof(lonlat_2d<float>)==8&&sizeof(cartesian_2d<float>)==8,"FP32 layout");
 lonlat_2d<double> od;od.x=90;od.y=45;lonlat_2d<float> of;of.x=90;of.y=45;
 Stats d,f;
 // Exhaust the complete integer domain, INCLUDING endpoints not drawn by %.
 for(int lat=-90;lat<=90;++lat)for(int lon=-180;lon<=180;++lon){
  lonlat_2d<double> p;p.x=lon;p.y=lat;lonlat_2d<float> q;q.x=lon;q.y=lat;
  auto a=element_double(od,p);auto b=element_float(of,q);double ds[2];float fs[2];
  source_double(lon,lat,90,45,ds);source_float(lon,lat,90,45,fs);
  ck(bits(a.x)==bits(ds[0])&&bits(a.y)==bits(ds[1]),"fixture literal double");
  ck(bits(b.x)==bits(fs[0])&&bits(b.y)==bits(fs[1]),"fixture literal float");
  inspect(lon,lat,a.x,a.y,false,d);inspect(lon,lat,b.x,b.y,true,f);
 }
 ck(d.bad_x==0&&d.bad_y==0,"exhaustive FP64 ideal strict1e-3");
 ck(f.bad_x==0&&f.bad_y==0,"exhaustive FP32 ideal strict1e-3");
 // Physical status is reported, not hidden by changing tolerance.
 std::printf("exhaustive_integer_fixtures: FP64 max_xy=[%.18Lg,%.18Lg]; FP32 max_xy=[%.18Lg,%.18Lg], physical_violations=[%llu,%llu]\n",d.max_x,d.max_y,f.max_x,f.max_y,(unsigned long long)f.bad_x,(unsigned long long)f.bad_y);
 // Strict inequality boundary and source vector algebra, with no new templates.
 vec_2d<double>a={0,0},b={1e-3,0};ck(!(a==b),"strict equality tolerance boundary");
 b.x=std::nextafter(1e-3,0.);ck(a==b,"strict equality below boundary");
 vec_2d<double>u={2,3},v={5,7};ck(dot(u,v)==31&&det(u,v)==-1,"dot/determinant known math");
 ck((u+v).x==7&&(u-v).y==-4&&(2.*u).y==6,"source vector algebra");
}
static Stats validate(const char*path,unsigned type,RawRng&rng){
 FILE*f=std::fopen(path,"rb");ck(f!=nullptr,"capture open");uint64_t h[4];ck(std::fread(h,sizeof h,1,f)==1,"header read");
 ck(h[0]==0x434f4f5244303031ULL&&h[1]==type&&h[2]>0&&h[2]<=INT32_MAX&&h[3]==(type==0?16:8),"header metadata");
 ck(std::fseek(f,0,SEEK_END)==0&&std::ftell(f)==long(32+3*h[2]*h[3])&&std::fseek(f,32,SEEK_SET)==0,"extent before allocation");
 size_t n=h[2],bytes=n*h[3];std::vector<unsigned char>in(bytes),out(bytes),ref(bytes);
 for(void*p:{static_cast<void*>(in.data()),static_cast<void*>(out.data()),static_cast<void*>(ref.data())})ck(std::fread(p,1,bytes,f)==bytes,"complete array read");
 ck(std::fgetc(f)==EOF&&std::fclose(f)==0,"EOF and close");Stats s;
 for(size_t i=0;i<n;++i){
  int lon=int(rng.next()%360)-180,lat=int(rng.next()%180)-90;
  if(type==0){double p[2],a[2],b[2],c[2];std::memcpy(p,in.data()+i*16,16);std::memcpy(a,out.data()+i*16,16);std::memcpy(b,ref.data()+i*16,16);
   ck(p[0]==lon&&p[1]==lat,"actual FP64 RNG inputs");source_double(p[0],p[1],90,45,c);
   ck(bits(a[0])==bits(c[0])&&bits(a[1])==bits(c[1]),"actual FP64 original source fields");
   ck(bits(a[0])==bits(b[0])&&bits(a[1])==bits(b[1]),"actual FP64 reference bits");inspect(p[0],p[1],a[0],a[1],false,s);
  }else{float p[2],a[2],b[2],c[2];std::memcpy(p,in.data()+i*8,8);std::memcpy(a,out.data()+i*8,8);std::memcpy(b,ref.data()+i*8,8);
   ck(p[0]==lon&&p[1]==lat,"actual FP32 continued RNG inputs");source_float(p[0],p[1],90,45,c);
   ck(bits(a[0])==bits(c[0])&&bits(a[1])==bits(c[1]),"actual FP32 original source fields");
   ck(bits(a[0])==bits(b[0])&&bits(a[1])==bits(b[1]),"actual FP32 reference bits");inspect(p[0],p[1],a[0],a[1],true,s);
  }
 }
 std::printf("actual FP%u n=%zu max_abs_error_xy=[%.18Lg,%.18Lg] worst_x_lonlat=[%g,%g] worst_y_lonlat=[%g,%g] strict1e-3_violations_xy=[%llu,%llu] max_staged_cos_deviation=%.18Lg\n",type==0?64:32,n,s.max_x,s.max_y,s.worst_x_lon,s.worst_x_lat,s.worst_y_lon,s.worst_y_lat,(unsigned long long)s.bad_x,(unsigned long long)s.bad_y,s.max_stage);
 return s;
}
int main(int argc,char**argv){
 ck(std::fegetround()==FE_TONEAREST,"default RNE");fixtures();bool ok=true;
 if(argc==3){RawRng rng;Stats d=validate(argv[1],0,rng);Stats f=validate(argv[2],1,rng);ok=!(d.bad_x||d.bad_y||f.bad_x||f.bad_y);}
 else ck(argc==1,"two captures required in source type order");
 std::printf("%s independent physical strictabs1e-3; source/stage/RNG checks=%llu\n",ok?"PASS":"FAIL",(unsigned long long)checks);
 return ok?0:2;
}
