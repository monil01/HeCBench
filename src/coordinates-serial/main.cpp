#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <climits>
#include <vector>
#include <new>
#include <exception>
#include "functions.hpp"
// Original driver template; source type order, RNG, copies and host10 retained.
template<typename T>
bool coordinates_transform(const int num_coords,const int repeat){
 static_assert(sizeof(lonlat_2d<T>)==2*sizeof(T)&&sizeof(cartesian_2d<T>)==2*sizeof(T),"Source pair layout without padding");
 std::vector<lonlat_2d<T>> h_input(num_coords);
 std::vector<cartesian_2d<T>> h_output(num_coords),h_ref_output(num_coords);
 lonlat_2d<T> origin;origin.x=T(90);origin.y=T(45);
 for(int i=0;i<num_coords;++i){h_input[i].x=T(std::rand()%360-180);h_input[i].y=T(std::rand()%180-90);}
 std::vector<lonlat_2d<T>> d_input=h_input;
 std::vector<cartesian_2d<T>> d_output(num_coords);
 size_t bytes=size_t(num_coords)*sizeof(lonlat_2d<T>);
 bool copied=std::memcmp(h_input.data(),d_input.data(),bytes)==0;
 auto start=std::chrono::steady_clock::now();
 for(int i=0;i<repeat;++i)transform(d_input.data(),d_output.data(),num_coords,origin);
 auto end=std::chrono::steady_clock::now();
 auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
 std::printf("Average execution time of device transform: %f (us)\n",(time*1e-3f)/repeat);
 h_output=d_output;
 copied=copied&&std::memcmp(h_output.data(),d_output.data(),bytes)==0;
 start=std::chrono::steady_clock::now();
 for(int i=0;i<10;++i)reference(h_input.data(),h_ref_output.data(),num_coords,origin);
 end=std::chrono::steady_clock::now();
 time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
 std::printf("Average execution time of host transform: %f (us)\n",(time*1e-3f)/10);
 bool ok=true;
 for(int i=0;i<num_coords;++i)if(!(h_output[i]==h_ref_output[i])){ok=false;break;}
 std::fprintf(stderr,"Complete source input/output copy equality: %s; bytes=%zu\n",copied?"PASS":"FAIL",2*bytes);
 bool io=capture(sizeof(T)==8?0:1,num_coords,h_input.data(),h_output.data(),h_ref_output.data(),sizeof(lonlat_2d<T>));
 std::printf("%s\n",ok?"PASS":"FAIL");std::fflush(stdout);
 return ok&&copied&&io;
}
static bool positive(const char*s,int&n){errno=0;char*e;long x=std::strtol(s,&e,10);if(errno||!s[0]||*e||x<=0||x>INT_MAX)return false;n=int(x);return true;}
int main(int argc,char**argv){
 int n=0,repeat=0;if(argc!=3||!positive(argv[1],n)||!positive(argv[2],repeat)){
  std::fprintf(stderr,"Usage: %s <number of coordinates> <repeat> (positive integers)\n",argv[0]);return 1;
 }
 std::srand(123); // ONCE, float continues AFTER every double input draw.
 try{
  std::printf("\nDouble-precision coordinates transform\n");
  bool d=coordinates_transform<double>(n,repeat);
  std::printf("\nSingle-precision coordinates transform\n");
  bool f=coordinates_transform<float>(n,repeat);
  return d&&f?0:1;
 }catch(const std::exception&e){std::fprintf(stderr,"Allocation/host failure: %s\n",e.what());return 1;}
}
