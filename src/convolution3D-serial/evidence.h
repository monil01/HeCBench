// Optional actual-field observer. Nothing recorded here feeds computation.
#pragma once
#include <cstdint>
#include <cstring>

struct Evidence {
  FILE *file = nullptr;
  std::vector<float> first;
  uint64_t completed = 0;
  explicit Evidence(int timed_repeat) {
    if (const char *path = std::getenv("CONV3D_CAPTURE")) {
      file = std::fopen(path,"wbx");
      if (!file) {std::perror("capture exclusive open");std::exit(2);}
      const uint64_t h[]={0x434f4e5633444331ULL,1,uint64_t(timed_repeat),2};
      write(h,sizeof(h));
    }
  }
  void write(const void *p,size_t n) {
    if(file && std::fwrite(p,1,n,file)!=n) {std::perror("capture write");std::exit(2);}
  }
  void begin(int phase,int repeat,int N,int C,int M,int Win,int Hin,int K,
             const std::vector<float> &weights,const std::vector<float> &input,
             size_t output_count,const std::vector<uint32_t> &draws) {
    if(!file)return;
    const uint64_t h[]={0x5048415345433344ULL,uint64_t(phase),uint64_t(repeat),uint64_t(N),
      uint64_t(C),uint64_t(M),uint64_t(Win),uint64_t(Hin),uint64_t(K),uint64_t(input.size()),
      uint64_t(weights.size()),uint64_t(output_count),32,123};
    write(h,sizeof(h));write(weights.data(),weights.size()*4);write(input.data(),input.size()*4);
    write(draws.data(),draws.size()*4);first.clear();completed=0;
  }
  void observe(const float *actual,size_t n,int iteration,int phase,int repeat) {
    if(!file)return;
    if(iteration==0) {first.assign(actual,actual+n);write(actual,n*4);}
    bool exact=first.size()==n && !std::memcmp(first.data(),actual,n*4);
    const uint64_t row[]={uint64_t(iteration),uint64_t(n),uint64_t(!exact),0x4652414d45334431ULL};
    write(row,sizeof(row));++completed;
    if(!exact) {std::fprintf(stderr,"actual output mismatch phase%d iteration%d\n",phase,iteration);std::exit(2);}
    if(iteration==0 || (iteration+1)%25==0 || iteration+1==repeat) {
      std::printf("Observed phase %d physical call %d/%d: %zu cells bit-exact\n",phase,iteration+1,repeat,n);
      std::fflush(stdout);
    }
  }
  void end(const std::vector<float> &reference,bool ok) {
    if(!file)return;
    write(reference.data(),reference.size()*4);
    const uint64_t footer[]={completed,uint64_t(ok),0x454e445048334431ULL};write(footer,sizeof(footer));
  }
  void close() {
    if(file && std::fclose(file)) {std::perror("capture close");std::exit(2);}
    file=nullptr;
  }
};
