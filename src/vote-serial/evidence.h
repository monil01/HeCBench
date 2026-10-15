// Whole-actual-state observer, lossless repeat encoding only after full checks.
#pragma once
#include <cstdint>
#include <cstring>

struct Evidence {
  FILE *file=nullptr;
  unsigned char first[512]{};
  uint64_t done=0,fields=0,total_steps=0,total_collectives=0,total_lane_votes=0;
  int kind=0,phase=0,repeat=0;
  size_t count=0,unit=0;
  explicit Evidence(int iterations,const unsigned int *input) {
    if(const char *path=std::getenv("VOTE_CAPTURE")) {
      file=std::fopen(path,"wbx");
      if(!file) {std::perror("capture exclusive open");std::exit(2);}
      const uint64_t h[]={0x564f544543415031ULL,1,uint64_t(iterations),4,32,6};
      write(h,sizeof(h));write(input,128*4);
    }
  }
  void write(const void *p,size_t n) {
    if(file && std::fwrite(p,1,n,file)!=n) {std::perror("capture write");std::exit(2);}
  }
  void begin(int k,int p,int iterations) {
    kind=k;phase=p;repeat=iterations;done=0;fields=0;
    count=k==2?(p==0?224:288):128;unit=k==2?1:4;
    const uint64_t h[]={uint64_t(k),uint64_t(p),uint64_t(iterations),uint64_t(count),
                         uint64_t(unit),uint64_t(k==2&&p==0?64:0)};
    write(h,sizeof(h));
  }
  void observe(const void *actual) {
    if(!file)return;
    size_t bytes=count*unit;
    if(done==0) {std::memcpy(first,actual,bytes);write(actual,bytes);}
    if(std::memcmp(first,actual,bytes)) {std::fprintf(stderr,"whole-state mismatch kind%d phase%d iteration%llu\n",
        kind,phase,(unsigned long long)done);std::exit(2);}
    ++done;fields+=count;++total_steps;
    total_collectives+=kind==2?6:4;total_lane_votes+=32*(kind==2?6:4);
    if(done%1000000==0 || done==uint64_t(repeat)) {
      uint64_t start=((done-1)/1000000)*1000000;
      const uint64_t row[]={start,done,done,fields,0};write(row,sizeof(row));
    }
  }
  void end() {
    if(!file)return;
    const uint64_t footer[]={done,fields,0,0x454e44564f544531ULL};write(footer,sizeof(footer));
    std::printf("Observed kind %d phase %d: %llu iterations, %llu complete defined fields\n",kind,phase,
                (unsigned long long)done,(unsigned long long)fields);std::fflush(stdout);
  }
  void reset(const bool *info) {
    const uint64_t h[]={0x5245534554565431ULL,288};write(h,sizeof(h));write(info,288);
  }
  void finish(const int *errors) {
    if(!file)return;
    write(errors,3*sizeof(int));
    const uint64_t f[]={total_steps,total_collectives,total_lane_votes,0x454e44564f544531ULL};write(f,sizeof(f));
    if(std::fclose(file)) {std::perror("capture close");std::exit(2);}file=nullptr;
  }
};
