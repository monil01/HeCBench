// Test-only independent inverse-index mathematics plus untouched source CPU.
#include <cstdint>
#include <cmath>
#define main production_main
#include "main.cpp"
#undef main
namespace original {
#include "../asta-omp/support/verify.h"
}

static void need(bool yes,const char* what) {
  if(!yes) { fprintf(stderr,"FAIL: %s\n",what); exit(1); }
}
static void pattern(FP& value,size_t index) {
  // Unique bit patterns including sign, infinities, NaNs and subnormal fixtures;
  // a transpose must COPY bits, never do FP arithmetic or quantize them.
  if(sizeof(FP)==4) {
    uint32_t bits=static_cast<uint32_t>(index)*0x9e3779b9u;
    if(index<8) { const uint32_t edge[]={0,0x80000000u,0x7f800000u,0xff800000u,
      0x7fc12345u,0x7f812345u,1,0x807fffffu}; bits=edge[index]; }
    memcpy(&value,&bits,sizeof(value));
  } else {
    uint64_t bits=static_cast<uint64_t>(index)*0x9e3779b97f4a7c15ULL;
    if(index<8) {const uint64_t edge[]={0,0x8000000000000000ULL,0x7ff0000000000000ULL,
      0xfff0000000000000ULL,0x7ff8123456789000ULL,0x7ff0123456789000ULL,1,0x800fffffffffffffULL}; bits=edge[index];}
    memcpy(&value,&bits,sizeof(value));
  }
}
static void inverse_oracle(const FP* input,FP* expected,int A,int B,int b) {
  const size_t count=static_cast<size_t>(A)*B*b;
  for(size_t out=0;out<count;++out) {
    const size_t offset=out%b;
    const size_t position=out/b;
    const size_t source_row=position%A,source_column=position/A;
    const size_t from=(source_row*B+source_column)*b+offset;
    memcpy(expected+out,input+from,sizeof(FP));
  }
}
static int gcd(int a,int b) {while(b) {int t=a%b; a=b; b=t;} return a;}
static void fixture(int A,int B,int b,int threads,int blocks) {
  const size_t count=static_cast<size_t>(A)*B*b;
  std::vector<FP> input(count),actual(count),expected(count),source(count);
  for(size_t i=0;i<count;++i) pattern(input[i],i);
  actual=input;
  std::vector<int> finished(A*B);
  int head=0;
  transpose_cycles(A,B,b,blocks,threads,actual.data(),finished.data(),&head);
  inverse_oracle(input.data(),expected.data(),A,B,b);
  original::cpu_soa_asta(input.data(),source.data(),B*b,A,b);
  need(memcmp(actual.data(),expected.data(),count*sizeof(FP))==0,"all bit patterns vs independent inverse-index transpose");
  need(memcmp(actual.data(),source.data(),count*sizeof(FP))==0,"untouched original source CPU exact full fixture");
  need(head==A*B-1+blocks,"all teams dynamic head terminal claims");
  int fixed=0;
  for(int i=0;i<A*B;++i) {
    const int target=(i%B)*A+i/B;
    need(finished[i]==static_cast<int>(target!=i),"every fixed/cycle/endpoint flag");
    fixed+=target==i;
  }
  need(fixed==gcd(A-1,B-1)+1,"independent fixed-point count number theory");
  // Independent permutation bijection and complete cycle decomposition.
  std::vector<int> seen(A*B);
  for(int start=0;start<A*B;++start) if(!seen[start]) {
    int current=start;
    do {need(!seen[current],"disjoint finite permutation cycles"); seen[current]=1;
      current=(current%B)*A+current/B;
    } while(current!=start);
  }
}
static void fixtures() {
  size_t count=0;
  for(int A:{1,2,3,5,7,11}) for(int B:{1,2,4,7,13})
    for(int threads:{1,2,7,64,256}) for(int b:{1,threads,threads+1,3*threads+1,4*threads})
      for(int blocks:{1,5}) {fixture(A,B,b,threads,blocks); ++count;}
  // Fourth-unroll fixture: native OMP typo would replace its initial carry by
  // the lane count. Each lane/quarter holds different source bits here.
  fixture(17,19,32,8,16); ++count;
  printf("fixtures PASS: %zu shapes; all 4 unroll slots; 1..256 lanes; fixed/long cycles, "
    "head/flags/bijection; NaN/sign/subnormal bits; FP bytes=%zu\n",count,sizeof(FP));
}
static void readfile(const std::string& path,void* data,size_t bytes) {
  FILE* fp=fopen(path.c_str(),"rb"); need(fp,"open actual evidence");
  need(fread(data,1,bytes,fp)==bytes && fgetc(fp)==EOF,"actual evidence schema/length");
  need(fclose(fp)==0,"close actual evidence");
}
static void full(const char* directory) {
  need(sizeof(FP)==4,"original standard FP32 contract");
  const std::string path=std::string(directory)+"/";
  const int A=197,B=1113,b=32;
  const size_t count=static_cast<size_t>(A)*B*b,bytes=count*sizeof(FP);
  std::vector<FP> input(count),output(count),source(count),expected(count);
  std::vector<int> finished(A*B);
  readfile(path+"input.bin",input.data(),bytes);
  readfile(path+"output.bin",output.data(),bytes);
  readfile(path+"source.bin",source.data(),bytes);
  readfile(path+"finished.bin",finished.data(),finished.size()*sizeof(int));
  inverse_oracle(input.data(),expected.data(),A,B,b);
  need(memcmp(output.data(),expected.data(),bytes)==0,"full original independent inverse-index mathematics");
  original::cpu_soa_asta(input.data(),expected.data(),B*b,A,b);
  need(memcmp(output.data(),expected.data(),bytes)==0 && memcmp(source.data(),expected.data(),bytes)==0,
    "all actual source CPU and output values exact");
  uint64_t histogram[100]={};
  uint64_t sum_input_bits=0,sum_output_bits=0,xor_input=0,xor_output=0;
  srand(5432);
  for(size_t i=0;i<count;++i) {
    const int draw=rand()%100;
    const FP value=static_cast<FP>(draw)/100;
    need(memcmp(&input[i],&value,sizeof(FP))==0,"every original seed5432 RNG draw and FP32 input value");
    ++histogram[draw];
    uint32_t a,bits; memcpy(&a,&input[i],4); memcpy(&bits,&output[i],4);
    sum_input_bits+=a; sum_output_bits+=bits; xor_input^=a; xor_output^=bits;
    need(std::isfinite(input[i]) && std::isfinite(output[i]),"actual finite FP32 data");
  }
  need(sum_input_bits==sum_output_bits && xor_input==xor_output,"independent bit-sum/xor multiset invariants");
  size_t marked=0,fixed=0;
  for(int i=0;i<A*B;++i) {
    const bool moved=(i%B)*A+i/B!=i;
    need(finished[i]==static_cast<int>(moved),"all actual completed flags");
    marked+=finished[i]; fixed+=!moved;
  }
  need(marked==219256 && fixed==5 && fixed==static_cast<size_t>(gcd(A-1,B-1)+1),"full exact fixed-point and moved counts");
  printf("FULL PASS: elements=%zu sourceCPU_bitexact independent_inverse_index RNG5432_draws=%zu "
    "marked=%zu fixed=%zu sum_bits=%llu xor_bits=%llu histogram",count,count,marked,fixed,
    static_cast<unsigned long long>(sum_input_bits),static_cast<unsigned long long>(xor_input));
  for(uint64_t h:histogram) printf(" %llu",static_cast<unsigned long long>(h));
  printf("\n");
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==2) full(argv[1]); else need(argc==1,"verify [standard evidence directory]");
}
