// Independent test program: original literal CPU formula and vector geometry.
#include "distance.h"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
void pristine_source_distance(const double4*,double*,int,int);
static uint64_t assertions=0,source_checks=0,math_checks=0,edge_nonfinite=0;
static long double max_actual_error=0,max_fixture_error=0,max_edge_error=0;
static void require(bool ok,const char *message){++assertions;if(!ok)throw std::runtime_error(message);}
static bool bits(double a,double b){return memcmp(&a,&b,sizeof(a))==0;}
static double source_cpu(const double4 *input,int i) {
    double a_lat = input[i].x;
    double a_lon = input[i].y;
    double b_lat = input[i].z;
    double b_lon = input[i].w;

    auto ax = a_lon * DEGREE_TO_RADIAN;
    auto ay = a_lat * DEGREE_TO_RADIAN;
    auto bx = b_lon * DEGREE_TO_RADIAN;
    auto by = b_lat * DEGREE_TO_RADIAN;

    // haversine formula
    auto x        = (bx - ax) / 2.0;
    auto y        = (by - ay) / 2.0;
    auto sinysqrd = sin(y) * sin(y);
    auto sinxsqrd = sin(x) * sin(x);
    auto scale    = cos(ay) * cos(by);
    return 2.0 * EARTH_RADIUS_KM * asin(sqrt(sinysqrd + sinxsqrd * scale));
}
// Spherical unit vectors and cross/dot atan2 central angle, not Haversine.
// Higher precision is restricted to tests, never production.
static long double spherical(const double4 &p) {
  long double radians=acosl(-1.L)/180.L;
  long double a=p.x*radians,b=p.y*radians,c=p.z*radians,d=p.w*radians;
  long double ax=cosl(a)*cosl(b),ay=cosl(a)*sinl(b),az=sinl(a);
  long double bx=cosl(c)*cosl(d),by=cosl(c)*sinl(d),bz=sinl(c);
  long double x=ay*bz-az*by,y=az*bx-ax*bz,z=ax*by-ay*bx;
  long double cross=hypotl(hypotl(x,y),z),dot=ax*bx+ay*by+az*bz;
  return 6371.L*atan2l(cross,dot);
}
static void compare_source(double actual,double expected) {
  ++source_checks;
  if(std::isnan(expected)){require(std::isnan(actual),"source antipodal NaN behavior changed");return;}
  require(bits(actual,expected),"original FP64 CPU result bits differ");
}
static void compare_math(double actual,const double4 &input,bool edge,bool full) {
  ++math_checks;long double expected=spherical(input);
  require(std::isfinite(expected),"independent central angle not finite");
  require(expected>=0&&expected<=acosl(-1.L)*6371.L+1e-10L,"independent spherical distance range");
  if(!std::isfinite(actual)) {
    require(edge,"nonfinite actual distance outside documented antipodal diagnostic");
    ++edge_nonfinite;return;
  }
  long double error=fabsl(actual-expected);
  if(edge)max_edge_error=std::max(max_edge_error,error);
  else if(full)max_actual_error=std::max(max_actual_error,error);
  else max_fixture_error=std::max(max_fixture_error,error);
  require(error<=1e-3L*std::max(1.L,fabsl(expected)),"independent spherical distance exceeds runbook tolerance");
  require(actual>=0&&actual<=double(acosl(-1.L)*6371.L)+1e-7,"source spherical range violated");
}
static void fixture_points() {
  std::vector<double4> points={
    {0,0,0,0},{0,0,0,90},{0,0,90,0},{0,0,0,180},
    {90,-180,90,180},{-90,0,-90,90},{90,0,-90,0},
    {0,179.999,0,-179.999},{37.4,-122.1,37.400000000001,-122.1},
    {0,0,0,1e-9},{51.5074,-.1278,40.7128,-74.006},
    {-33.8688,151.2093,51.5074,-.1278},{89.999999,-45,89.999999,135},
    {0,-180,0,180},{-90,-180,90,180}};
  std::vector<double>out(points.size());
  haversine_calls=haversine_evaluations=0;
  distance_device(points.data(),out.data(),int(points.size()),3);
  std::vector<double>pristine(points.size());
  pristine_source_distance(points.data(),pristine.data(),int(points.size()),1);
  require(haversine_calls==3&&haversine_evaluations==3*points.size(),"physical fixture repeats/points lost");
  for(size_t i=0;i<points.size();++i){compare_source(out[i],pristine[i]);compare_source(out[i],source_cpu(points.data(),int(i)));compare_math(out[i],points[i],false,false);}
  require(fabs(out[1]-double(acosl(-1.L)*6371.L/2))<1e-8,"known equatorial quarter circle");
  require(fabs(out[2]-double(acosl(-1.L)*6371.L/2))<1e-8,"known meridian quarter circle");
  require(fabs(out[3]-double(acosl(-1.L)*6371.L))<1e-8,"known equatorial antipode");
  require(out[0]==0,"coincident point");
  // Prefix/tail fixtures match source flat n and CUDA's 256-lane guard.
  const int sizes[]={0,1,2,31,255,256,257,513};
  for(int n:sizes) {
    std::vector<double4>a(n);std::vector<double>o(n+2,-17);
    for(int i=0;i<n;++i)a[i]=points[size_t(i)%points.size()];
    haversine_calls=haversine_evaluations=0;
    distance_device(a.data(),o.data()+1,n,2);
    require(haversine_calls==2&&haversine_evaluations==uint64_t(2*n),"all bounded points/repeats not executed");
    require(o.front()==-17&&o.back()==-17,"tail guard overwritten");
    for(int i=0;i<n;++i){compare_source(o[i+1],source_cpu(a.data(),i));compare_math(o[i+1],a[i],false,false);}
  }
}
static void antipodal_diagnostics() {
  std::vector<double4> a;
  const double latitudes[]={-89.999,-67.5,-45,-23.4,-.01,0,.01,23.4,45,67.5,89.999};
  const double gaps[]={0,1e-12,1e-10,1e-8,1e-6,.001};
  for(double lat:latitudes)for(double gap:gaps)a.push_back({lat,-160,-lat,20-gap});
  for(int i=-899;i<=899;++i)for(double offset:{-1e-12,0.,1e-12})
    a.push_back({i/10.,-160,-i/10.+offset,20});
  std::vector<double>out(a.size());distance_once(a.data(),out.data(),int(a.size()));
  for(size_t i=0;i<a.size();++i){compare_source(out[i],source_cpu(a.data(),int(i)));compare_math(out[i],a[i],true,false);}
  printf("Antipodal diagnostics: %zu cases, source_nonfinite=%llu, worst_finite_abs_km=%.12Lg; no source clamp/precision change; not blanket physical accuracy\n",a.size(),(unsigned long long)edge_nonfinite,max_edge_error);
}
static const int cities_count=2097152,refs_count=6;
static const int refs[]={436483,1952407,627919,377884,442703,1863423};
static std::vector<double4> original_input(const char *path) {
  FILE*f=fopen(path,"r");if(!f)throw std::runtime_error("source input open failed");
  std::vector<double4>base(cities_count);
  for(auto &p:base) {
    if(fscanf(f,"%lf %lf",&p.x,&p.y)!=2||!std::isfinite(p.x)||!std::isfinite(p.y)){fclose(f);throw std::runtime_error("short/nonfinite source input");}
    p.z=p.w=0;
  }
  fclose(f);return base;
}
static void source_data(const char *path) {
  auto base=original_input(path);uint64_t count=0;
  for(int r=0;r<refs_count;++r)for(int j=0;j<cities_count;++j) {
    double4 p={base[j].x,base[j].y,base[refs[r]-1].x,base[refs[r]-1].y};
    double value=source_cpu(&p,0);
    require(std::isfinite(value),"authentic source formula nonfinite; native must not claim PASS");
    compare_math(value,p,false,true);++count;
  }
  printf("Complete authentic-prefix source/math diagnostic PASS: cities=%d refs=%d distances=%llu max_abs_km=%.12Lg; not a reduced native standard\n",cities_count,refs_count,(unsigned long long)count,max_actual_error);
}
static void read_items(FILE*f,void*p,size_t size,size_t n){if(fread(p,size,n,f)!=n)throw std::runtime_error("short actual snapshot");}
static void captured(const char *path,const char *input) {
  FILE*f=fopen(path,"rb");if(!f)throw std::runtime_error("snapshot open failed");
  int h[5];uint64_t calls,evaluations;
  read_items(f,h,4,5);read_items(f,&calls,8,1);read_items(f,&evaluations,8,1);
  require(h[0]==0x48415631&&h[1]==cities_count&&h[2]==refs_count&&h[3]==cities_count*refs_count&&h[4]==100,"not original full shape/repetitions");
  require(calls==100&&evaluations==uint64_t(h[3])*100,"actual physical full work mismatch");
  std::vector<double4>actual(h[3]);std::vector<double>out(h[3]),expected(h[3]);
  read_items(f,actual.data(),sizeof(double4),actual.size());read_items(f,out.data(),8,out.size());read_items(f,expected.data(),8,expected.size());
  require(fgetc(f)==EOF,"extra snapshot bytes");fclose(f);
  auto base=original_input(input);
  std::vector<double>pristine(h[3]);
  pristine_source_distance(actual.data(),pristine.data(),h[3],1);
  for(int i=0;i<h[3];++i) {
    int city=i%cities_count,r=i/cities_count;
    require(bits(actual[i].x,base[city].x)&&bits(actual[i].y,base[city].y),"actual city input/order differs from source prefix");
    require(bits(actual[i].z,base[refs[r]-1].x)&&bits(actual[i].w,base[refs[r]-1].y),"actual one-based reference mapping differs");
    compare_source(out[i],expected[i]);compare_source(out[i],pristine[i]);compare_source(out[i],source_cpu(actual.data(),i));
    compare_math(out[i],actual[i],false,true);
    if((i+1)%cities_count==0){printf("Actual full reference block %d/%d source+independent PASS max_abs_km=%.12Lg\n",r+1,refs_count,max_actual_error);fflush(stdout);}
  }
  printf("ALL actual city/reference coordinates and %d outputs source-bit/independent-math PASS; calls=%llu evaluations=%llu\n",h[3],(unsigned long long)calls,(unsigned long long)evaluations);
}
int main(int argc,char**argv) {
  try {
    if(argc==3&&strcmp(argv[1],"--source-data")==0)source_data(argv[2]);
    else if(argc==3)captured(argv[1],argv[2]);
    else {require(argc==1,"usage: check [snapshot original-input] or check --source-data input");fixture_points();antipodal_diagnostics();}
    printf("Haversine source/math gates PASS assertions=%llu source_values=%llu math_values=%llu actual_max_abs_km=%.12Lg fixture_max_abs_km=%.12Lg source_edge_nonfinite=%llu\n",(unsigned long long)assertions,(unsigned long long)source_checks,(unsigned long long)math_checks,max_actual_error,max_fixture_error,(unsigned long long)edge_nonfinite);return 0;
  }catch(const std::exception&e){fprintf(stderr,"Haversine check FAIL: %s (assertions=%llu)\n",e.what(),(unsigned long long)assertions);return 1;}
}
