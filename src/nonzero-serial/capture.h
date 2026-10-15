#ifndef NONZERO_CAPTURE_H
#define NONZERO_CAPTURE_H
#include <cstring>
#include <string>
#include <limits>

// Observation only. Canonical evidence is NEVER returned to any production stage.
// All actual typed bits/prefix values/coordinates are checked before deduplication.
struct NonzeroCapture {
  std::string directory;
  FILE* ledger=nullptr;
  int group=0,type=0,rows=0,cols=0,repeats=0;
  int64_t items=0;
  std::vector<int8_t> canonical_input;
  std::vector<int64_t> canonical_flat;
  uint64_t input_checks=0,flat_checks=0,coordinate_checks=0,records=0;

  void fail(const char* reason) {
    std::fprintf(stderr,"NonZero actual capture failure: %s group=%d type=%d\n",reason,group,type);
    std::exit(3);
  }
  std::string path(const char* stage,int iteration) {
    char name[64];
    std::snprintf(name,sizeof(name),"/%s_%03d.bin",stage,iteration);
    return directory+name;
  }
  void write(const std::string& name,const void* data,size_t bytes) {
    FILE* f=std::fopen(name.c_str(),"wbx");
    if(!f) { std::perror(name.c_str()); fail("exclusive create"); }
    bool good=std::fwrite(data,1,bytes,f)==bytes;
    int closed=std::fclose(f);
    if(!good || closed) fail("full write");
  }
  void read(const std::string& name,void* data,size_t bytes) {
    FILE* f=std::fopen(name.c_str(),"rb");
    if(!f) { std::perror(name.c_str()); fail("canonical read"); }
    bool good=std::fread(data,1,bytes,f)==bytes && std::fgetc(f)==EOF;
    int closed=std::fclose(f);
    if(!good || closed) fail("canonical shape/read");
  }
  void start(int r,int c,int repeat) {
    const char* name=std::getenv("NONZERO_CAPTURE_DIR");
    if(!name) return;
    static_assert(sizeof(float)==4 && sizeof(double)==8 && std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,"IEEE capture ABI");
    directory=name; rows=r; cols=c; repeats=repeat; items=int64_t(r)*c;
    ledger=std::fopen((directory+"/stages.csv").c_str(),"wx");
    if(!ledger) fail("exclusive ledger create");
    std::fprintf(ledger,"group,type,iteration,stage,rows,cols,repeats,items,count,aux,checked,mismatches\n");
  }
  void begin(int g,int t) { group=g; type=t; }
  void input(int iteration,const void* actual) {
    if(!ledger) return;
    canonical_input.resize(items);
    if(group==0 && type==0) {
      std::memcpy(canonical_input.data(),actual,items);
      for(int64_t i=0;i<items;++i)
        if(canonical_input[i]<-1 || canonical_input[i]>1) fail("actual I8 domain");
      write(path("input",iteration),actual,items);
    } else {
      read(path("input",iteration),canonical_input.data(),items);
      for(int64_t i=0;i<items;++i)
        if(canonical_input[i]<-1 || canonical_input[i]>1) fail("canonical input domain");
      const uint64_t bits[5][3]={{0xff,0,1},{0xffff,0,1},{0xffffffff,0,1},
        {0xbf800000,0,0x3f800000},{0xbff0000000000000ULL,0,0x3ff0000000000000ULL}};
      const unsigned char* bytes=static_cast<const unsigned char*>(actual);
      const int widths[5]={1,2,4,4,8};
      // Fixed-width byte comparisons avoid float equality masking signed-zero bits.
      switch(widths[type]) {
        case 1: for(int64_t i=0;i<items;++i) {
          if(bytes[i]!=bits[type][canonical_input[i]+1]) fail("actual I8 bits");
        } break;
        case 2: for(int64_t i=0;i<items;++i) {
          uint16_t word; std::memcpy(&word,bytes+2*i,2);
          if(word!=bits[type][canonical_input[i]+1]) fail("actual I16 bits");
        } break;
        case 4: for(int64_t i=0;i<items;++i) {
          uint32_t word; std::memcpy(&word,bytes+4*i,4);
          if(word!=bits[type][canonical_input[i]+1]) fail("actual I32/FP32 bits");
        } break;
        case 8: for(int64_t i=0;i<items;++i) {
          uint64_t word; std::memcpy(&word,bytes+8*i,8);
          if(word!=bits[type][canonical_input[i]+1]) fail("actual FP64 bits");
        } break;
      }
    }
    input_checks+=items;
  }
  void record(int iteration,int stage,int64_t count,int64_t aux,uint64_t checked) {
    if(!ledger) return;
    if(std::fprintf(ledger,"%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%llu,0\n",
      group,type,iteration,stage,rows,cols,repeats,(long long)items,(long long)count,
      (long long)aux,(unsigned long long)checked)<0) fail("ledger write");
    ++records;
  }
  void count(int iteration,int64_t actual,int64_t expected) {
    if(!ledger) return;
    if(actual!=expected) fail("actual count");
    record(iteration,0,actual,expected,items);
  }
  void flat(int iteration,const int64_t* actual,int64_t selected,int64_t count) {
    if(!ledger) return;
    if(selected!=count || selected<0 || selected>items) fail("actual selected count");
    canonical_flat.resize(selected);
    if(group==0 && type==0) {
      std::memcpy(canonical_flat.data(),actual,selected*sizeof(int64_t));
      write(path("flat",iteration),actual,selected*sizeof(int64_t));
    } else {
      read(path("flat",iteration),canonical_flat.data(),selected*sizeof(int64_t));
      for(int64_t i=0;i<selected;++i)
        if(std::memcmp(actual+i,canonical_flat.data()+i,sizeof(int64_t))) fail("actual selected prefix bits");
    }
    flat_checks+=selected;
    record(iteration,1,selected,count,selected);
  }
  void coordinates(int iteration,const int64_t* actual,int64_t count) {
    if(!ledger) return;
    if(canonical_flat.size()!=static_cast<size_t>(count)) fail("coordinate shape");
    for(int64_t i=0;i<count;++i) {
      int64_t row=canonical_flat[i]/cols, col=canonical_flat[i]%cols;
      if(std::memcmp(actual+i,&row,sizeof(row)) || std::memcmp(actual+count+i,&col,sizeof(col)))
        fail("EVERY actual coordinate must match ACTUAL selected flat");
    }
    coordinate_checks+=2*count;
    record(iteration,2,count,count,2*count);
  }
  void finish() {
    if(!ledger) return;
    if(records!=uint64_t(repeats)*30 || input_checks!=uint64_t(items)*repeats*10 || coordinate_checks!=flat_checks*2)
      fail("incomplete all-actual coverage");
    int closed=std::fclose(ledger); ledger=nullptr;
    if(closed) fail("ledger close");
    std::string summary="records="+std::to_string(records)+"\ninput_values_bitchecked="+std::to_string(input_checks)+
      "\nselected_flat_values_checked="+std::to_string(flat_checks)+"\ncoordinate_values_checked="+std::to_string(coordinate_checks)+"\n";
    write(directory+"/coverage.txt",summary.data(),summary.size());
  }
};
static NonzeroCapture capture;
#endif
