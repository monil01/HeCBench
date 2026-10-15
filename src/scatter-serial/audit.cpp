#include "audit.h"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int current_type, current_op, repetitions, observed;
int64_t elements, buckets;
size_t word_size;
uint64_t max_bucket;
std::vector<unsigned char> expected;
std::string capture_dir;
void require(bool ok,const char *what) { if (!ok) throw std::runtime_error(what); }
uint64_t raw(const void *p,size_t i) {
  uint64_t bits=0; memcpy(&bits,static_cast<const unsigned char*>(p)+i*word_size,word_size); return bits;
}
// No production reduction or Reducer helper is used in the independent math.
uint64_t encode(int64_t value,bool empty) {
  uint64_t bits=0;
#define ENCODE(T) { T v; if (empty && current_op==MIN) v=std::numeric_limits<T>::max(); else if (empty && current_op==MAX) v=std::numeric_limits<T>::lowest(); else v=static_cast<T>(value); memcpy(&bits,&v,sizeof(v)); }
  switch(current_type) {
    case 0: ENCODE(int32_t) break;
    case 1: ENCODE(int64_t) break;
    case 2: ENCODE(float) break;
    case 3: ENCODE(double) break;
    default: throw std::runtime_error("type");
  }
#undef ENCODE
  return bits;
}
// Existing capture files are read-only comparisons, never production inputs.
struct Capture {
  FILE *file;
  bool writing;
  explicit Capture(const std::string &name):file(nullptr),writing(false) {
    file=fopen(name.c_str(),"rb");
    if (!file) {
      require(errno==ENOENT,"capture open read");
      file=fopen(name.c_str(),"wbx"); writing=true;
    }
    require(file!=nullptr,"capture exclusive open");
  }
  ~Capture() { if (file) fclose(file); }
  void bytes(const void *data,size_t size) {
    if (writing) require(fwrite(data,1,size,file)==size,"capture write");
    else {
      unsigned char buffer[65536];
      const unsigned char *p=static_cast<const unsigned char*>(data);
      while(size) {
        size_t amount=std::min(size,sizeof(buffer));
        require(fread(buffer,1,amount,file)==amount,"capture truncated");
        require(memcmp(buffer,p,amount)==0,"capture byte mismatch");
        p+=amount;size-=amount;
      }
    }
  }
  void close() {
    if (!writing) require(fgetc(file)==EOF && !ferror(file),"capture trailing/read error");
    FILE *f=file; file=nullptr; require(fclose(f)==0,"capture close");
  }
};
}

void audit_begin(const int64_t *h_idx,const void *h_src,const int64_t *d_idx,
                 const void *d_src,int64_t n,int type,ReductionType op,int repeat) {
  current_type=type; current_op=op; repetitions=repeat; observed=0;
  elements=n; buckets=n/2; word_size=(type==0 || type==2)?4:8;
  require(memcmp(h_idx,d_idx,size_t(n)*8)==0,"host/device complete index copy");
  require(memcmp(h_src,d_src,size_t(n)*word_size)==0,"host/device complete source copy");
  const char *dir=getenv("SCATTER_CAPTURE_DIR"); capture_dir=dir?dir:"";
  require(capture_dir.empty() || capture_dir[0]=='/',"capture directory must be absolute");
  std::vector<uint32_t> positive(buckets,0),negative(buckets,0);
  std::vector<unsigned char> signs(n);
  const uint64_t plus=encode(1,false),minus=encode(-1,false);
  for (int64_t i=0;i<n;++i) {
    require(d_idx[i]>=0 && d_idx[i]<buckets,"actual index range");
    uint64_t bits=raw(d_src,size_t(i));
    require(bits==plus || bits==minus,"actual source not typed +/-1");
    signs[i]=(bits==plus)?1:0;
    if (bits==plus) ++positive[d_idx[i]]; else ++negative[d_idx[i]];
  }
  if (!capture_dir.empty()) {
    Capture file(capture_dir+"/inputs.bin");
    uint64_t header[]={0x5343415454455231ULL,1,uint64_t(n),uint64_t(buckets),8,1};
    file.bytes(header,sizeof(header));
    file.bytes(d_idx,size_t(n)*8); // every ACTUAL copied index word
    file.bytes(signs.data(),size_t(n)); // lossless typed +/-1 dictionary
    file.close(); // every later typed input aliases only after whole-byte compare
  }
  expected.resize(size_t(buckets)*word_size); max_bucket=0;
  uint64_t total=0;
  for (int64_t i=0;i<buckets;++i) {
    uint64_t p=positive[i],m=negative[i],count=p+m;
    total+=count;max_bucket=std::max(max_bucket,count);
    int64_t value=0;
    if (op==MUL || op==DIV) value=(m%2)?-1:1;
    else if (op==SUM) value=int64_t(p)-int64_t(m);
    else if (op==MIN) value=m?-1:1;
    else if (op==MAX) value=p?1:-1;
    // Exact source-domain proof: each intermediate sum's magnitude <= count.
    require(type!=2 || op!=SUM || count<=16777216,"FP32 exact-integer proof bound exceeded");
    uint64_t bits=encode(value,count==0);
    memcpy(expected.data()+size_t(i)*word_size,&bits,word_size);
  }
  require(total==uint64_t(n),"histogram conservation");
}

void audit_output(const void *out,int iteration) {
  require(iteration==observed && iteration<repetitions,"physical repeat schedule");
  // Exact raw bits catches BOTH signs of error and every NaN/Inf, including
  // INT64 extrema which the original double conversion cannot distinguish.
  require(memcmp(out,expected.data(),expected.size())==0,"strict independent output mismatch");
  ++observed;
}

void audit_end(const void *ref,const void *out) {
  require(observed==repetitions,"missing physical calls");
  require(memcmp(ref,out,expected.size())==0,"complete original CPU fold mismatch");
  require(memcmp(ref,expected.data(),expected.size())==0,"source CPU versus independent math");
  if (!capture_dir.empty()) {
    char filename[64]; snprintf(filename,sizeof(filename),"/output-%d-%d.bin",current_type,current_op);
    std::map<uint64_t,unsigned char> codebook;
    std::vector<uint64_t> dictionary;
    std::vector<unsigned char> codes(size_t(buckets),0);
    for (int64_t i=0;i<buckets;++i) {
      uint64_t bits=raw(out,size_t(i));
      auto found=codebook.find(bits);
      if (found==codebook.end()) {
        require(dictionary.size()<256,"lossless output dictionary exceeds byte-code forecast");
        unsigned char code=static_cast<unsigned char>(dictionary.size());
        dictionary.push_back(bits);codebook[bits]=code;codes[i]=code;
      } else codes[i]=found->second;
    }
    Capture file(capture_dir+filename);
    uint64_t header[]={0x5343415454455232ULL,1,uint64_t(elements),uint64_t(buckets),
      uint64_t(current_type),uint64_t(current_op),uint64_t(repetitions),uint64_t(word_size),uint64_t(dictionary.size())};
    file.bytes(header,sizeof(header));file.bytes(dictionary.data(),dictionary.size()*8);
    file.bytes(codes.data(),codes.size());file.close();
  }
  printf("SCATTER_AUDIT type=%d op=%d inputs=%lld output_words=%lld calls=%d checked_words=%llu updates=%llu max_bucket=%llu exact=1\n",
    current_type,current_op,(long long)elements,(long long)buckets,observed,
    (unsigned long long)(uint64_t(buckets)*observed),
    (unsigned long long)(uint64_t(elements)*observed),(unsigned long long)max_bucket);
  fflush(stdout); // durable completed-case progress, outside timed computation
}
