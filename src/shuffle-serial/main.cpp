#include "shuffle.h"
#include <chrono>
#include <cmath>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <exception>
static const int pattern=-559038737; // Defined signed32 interpretation of source 0xDEADBEEF.
static bool positive(const char *s,int *v){char *e;errno=0;long n=std::strtol(s,&e,10);if(errno||e==s||*e||n<1||n>INT_MAX)return false;*v=int(n);return true;}
static bool field(FILE*f,const void*p,size_t n,bool comparing){
 if(!comparing)return std::fwrite(p,1,n,f)==n;
 const unsigned char *bytes=(const unsigned char*)p;unsigned char buffer[65536];
 while(n){size_t take=n<sizeof(buffer)?n:sizeof(buffer);if(std::fread(buffer,1,take,f)!=take||std::memcmp(buffer,bytes,take))return false;n-=take;bytes+=take;}
 return true;
}
static void save(FILE*f,const void*p,size_t n,bool cmp){if(f&&!field(f,p,n,cmp)){std::fprintf(stderr,"evidence I/O or actual bytes mismatch\n");std::exit(3);}}
static long long timed_broadcast(int repeat,int *out,int subgroup,bool pat){
 std::chrono::steady_clock::time_point begin;
 for(int64_t n=0;n<2LL*repeat;n++){
  if(n==repeat)begin=std::chrono::steady_clock::now();
  if(pat)bcast_pattern(pattern,out,subgroup);else bcast_xor(out,subgroup);
 }
 return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
}
static long long timed_transpose(int repeat,float*out,const float*in,int total,int sg){
 std::chrono::steady_clock::time_point begin;
 for(int64_t n=0;n<2LL*repeat;n++){
  if(n==repeat)begin=std::chrono::steady_clock::now();
  transpose_shfl(out,in,total,sg);
 }
 return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-begin).count();
}
int main(int argc,char**argv){
 int repeat,repeat2;
 if(argc!=3||!positive(argv[1],&repeat)||!positive(argv[2],&repeat2)){
  std::fprintf(stderr,"Usage: %s <repeat for broadcast> <repeat for matrix transpose>\n",argv[0]);return 1;
 }
 int total=1<<27;
 if(const char *test=std::getenv("SHUFFLE_TEST_TOTAL")){
  if(!positive(test,&total)||total%(32)||total>(1<<27))return 1;
 }
 const char *path=std::getenv("SHUFFLE_CAPTURE"),*comparison=std::getenv("SHUFFLE_COMPARE");
 if(path&&comparison)return 3;
 if(comparison)path=comparison;
 FILE*f=path?std::fopen(path,comparison?"rb":"wbx"):nullptr;
 if(path&&!f)return 3;
 uint64_t header[4]={0x53485546464c4531ULL,unsigned(total),unsigned(repeat),unsigned(repeat2)};
 save(f,header,32,comparison);
 try {
  int out[256],device_out[256];
  for(int pat=0;pat<2;pat++){
   std::printf("Broadcast using the shuffle%s function (subgroup sizes 8, 16, and 32) \n",pat?"":" xor");
   for(int sg:{8,16,32}){
    auto time=timed_broadcast(repeat,device_out,sg,pat);
    if(sg==8 && !pat && std::getenv("SHUFFLE_TEST_CORRUPT_BCAST"))device_out[0]^=1;
    std::memcpy(out,device_out,sizeof(out));
    std::printf("Average kernel time (subgroup size = %d): %f (us)\n",sg,time*1e-3f/repeat);
    int expected=pat?pattern:0;if(!pat)for(int i=0;i<sg;i++)expected+=i;
    bool ok=true;for(int i=0;i<256;i++)if(out[i]!=expected)ok=false;
    std::printf("%s\n",ok?"PASS":"FAIL");if(!ok)return 2;
    uint64_t record[3]={unsigned(sg),unsigned(pat),broadcast_calls(sg,pat)};
    if(record[2]!=2ULL*unsigned(repeat))return 2;
    save(f,record,24,comparison);save(f,out,sizeof(out),comparison);
   }
  }
  std::printf("matrix transpose using the shuffle function (subgroup sizes are 8, 16, and 32)\n");
  std::vector<float> Matrix(total),TransposeMatrix(total),cpuTransposeMatrix(total),deviceMatrix(total),deviceOutput(total);
  for(int i=0;i<total;i++)Matrix[i]=float(i)*10.0f;
  std::memcpy(deviceMatrix.data(),Matrix.data(),size_t(total)*4);
  save(f,deviceMatrix.data(),size_t(total)*4,comparison);
  for(int sg:{8,16,32}){
   auto time=timed_transpose(repeat2,deviceOutput.data(),deviceMatrix.data(),total,sg);
   if(sg==8 && std::getenv("SHUFFLE_TEST_NAN"))deviceOutput[0]=NAN;
   std::printf("Average kernel time (subgroup size = %d): %f (us)\n",sg,time*1e-3f/repeat2);
   std::memcpy(TransposeMatrix.data(),deviceOutput.data(),size_t(total)*4);
   matrixTransposeCPUReference(cpuTransposeMatrix.data(),Matrix.data(),total/sg,sg);
   bool ok=true;for(int i=0;i<total;i++)if(!std::isfinite(TransposeMatrix[i])||std::fabs(TransposeMatrix[i]-cpuTransposeMatrix[i])>1e-6f){ok=false;break;}
   std::printf("%s\n",ok?"PASS":"FAIL");if(!ok)return 2;
   // Own CPU output is represented by this actual field ONLY after ALL bits agree.
   if(std::memcmp(TransposeMatrix.data(),cpuTransposeMatrix.data(),size_t(total)*4))return 2;
   uint64_t record[3]={unsigned(sg),transpose_calls(sg),1};
   if(record[1]!=2ULL*unsigned(repeat2))return 2;
   save(f,record,24,comparison);save(f,TransposeMatrix.data(),size_t(total)*4,comparison);
  }
  if(f){if(comparison&&(std::fgetc(f)!=EOF||std::ferror(f)))return 3;if(!comparison&&std::fflush(f))return 3;if(std::fclose(f))return 3;}
  return 0;
 }catch(const std::exception &e){std::fprintf(stderr,"allocation/runtime: %s\n",e.what());return 2;}
}
