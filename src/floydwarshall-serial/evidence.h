#pragma once
#include <cstdint>
#include <vector>

// Every whole actual post-repeat state is compared before repeat encoding.
struct Evidence {
  FILE *file=nullptr;
  size_t cells=0;
  const unsigned *initialD=nullptr,*initialP=nullptr;
  std::vector<unsigned> firstD,firstP;
  uint64_t completed=0,fields=0;
  static void fail(const char *s) {std::fprintf(stderr,"evidence failure %s\n",s);std::exit(2);}
  void write(const void *p,size_t n) {if(file&&std::fwrite(p,1,n,file)!=n)fail("write");}
  Evidence(unsigned requested,unsigned n,unsigned iterations,unsigned block,const unsigned *raw,
           const unsigned *d,const unsigned *p):cells(size_t(n)*n),initialD(d),initialP(p) {
    if(const char *path=std::getenv("FW_CAPTURE")) {
      file=std::fopen(path,"wbx");if(!file)fail("exclusive open");
      const uint64_t h[]={0x4657455649443031ULL,1,requested,n,iterations,block,200,2,uint64_t(cells)};
      write(h,sizeof(h));write(raw,cells*4);write(d,cells*4);write(p,cells*4);fields=3*cells;
      firstD.resize(cells);firstP.resize(cells);
    }
  }
  void before(const unsigned *d,const unsigned *p) {
    if(!file)return;
    const unsigned *expectedP=completed?firstP.data():initialP;
    if(std::memcmp(d,initialD,cells*4)||std::memcmp(p,expectedP,cells*4))fail("reset D/persistent P before physical closure");
    fields+=2*cells;
  }
  void after(const unsigned *d,const unsigned *p) {
    if(!file)return;
    if(!completed) {std::memcpy(firstD.data(),d,cells*4);std::memcpy(firstP.data(),p,cells*4);
      write(d,cells*4);write(p,cells*4);}
    if(std::memcmp(firstD.data(),d,cells*4)||std::memcmp(firstP.data(),p,cells*4))fail("whole actual post-repeat D/P mismatch");
    const uint64_t row[]={completed,uint64_t(cells),uint64_t(cells),uint64_t(2*cells),0};write(row,sizeof(row));
    ++completed;fields+=2*cells;
    std::printf("Observed closure %llu whole_distance_and_path_cells=%llu\n",(unsigned long long)completed,
                (unsigned long long)(2*cells));std::fflush(stdout);
  }
  void finish(const unsigned *d,const unsigned *p,int native) {
    if(!file)return;
    write(d,cells*4);write(p,cells*4);write(&native,sizeof(native));fields+=2*cells;
    const uint64_t footer[]={completed,fields,0,0x4657454e44303031ULL};write(footer,sizeof(footer));
    if(std::fclose(file))fail("close");
    file=nullptr;
  }
};
