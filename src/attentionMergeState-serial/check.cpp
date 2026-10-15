#include "attention.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <map>

static unsigned long long checks = 0;
static long double max_v = 0, max_l = 0;
static void expect(bool ok, const char *what) {
  ++checks;
  if (!ok) throw std::runtime_error(what);
}
struct Buffer {
  void *p;
  explicit Buffer(size_t bytes) : p(std::malloc(bytes)) { if (!p) throw std::bad_alloc(); }
  ~Buffer() { std::free(p); }
};
// Diagnostic IEEE decoding/rounding is mathematical, not production casts.
static long double decode(uint16_t bits, bool bf) {
  int mantissa = bf ? 7 : 10, bias = bf ? 127 : 15;
  int fraction = bits & ((1<<mantissa)-1);
  int exponent = (bits & 0x7fff) >> mantissa;
  int maximum = bf ? 255 : 31;
  long double v;
  if (exponent == maximum) v = fraction ? std::numeric_limits<long double>::quiet_NaN() : std::numeric_limits<long double>::infinity();
  else v = std::ldexp((long double)(exponent ? (1<<mantissa)+fraction : fraction),
                     (exponent ? exponent-bias : 1-bias)-mantissa);
  return bits & 0x8000 ? -v : v;
}
static long double value(const void *p, size_t i, int dtype) {
  if (dtype == 0) { float x; std::memcpy(&x,(const char*)p+4*i,4); return x; }
  uint16_t bits; std::memcpy(&bits,(const char*)p+2*i,2);
  return decode(bits,dtype==2);
}
static unsigned nearest_even(long double x) {
  long double low = std::floor(x), frac = x-low;
  unsigned n = (unsigned)low;
  return n + (frac > .5L || (frac == .5L && (n&1)));
}
static uint16_t quantize(long double x, bool bf) {
  uint16_t sign = std::signbit(x) ? 0x8000 : 0;
  int mantissa = bf ? 7 : 10, bias = bf ? 127 : 15, maxexp = bf ? 255 : 31;
  if (std::isnan(x)) return sign | (maxexp<<mantissa) | (1<<(mantissa-1));
  if (std::isinf(x)) return sign | (maxexp<<mantissa);
  x = std::fabs(x);
  if (x == 0) return sign;
  int e;
  std::frexp(x,&e);
  int exponent = e-1+bias;
  if (exponent <= 0) return sign | nearest_even(std::ldexp(x,bias-1+mantissa));
  if (exponent >= maxexp) return sign | (maxexp<<mantissa);
  unsigned fraction = nearest_even(std::ldexp(x,mantissa-(e-1)));
  if (fraction == (2U<<mantissa)) { fraction >>= 1; ++exponent; }
  if (exponent >= maxexp) return sign | (maxexp<<mantissa);
  return sign | (exponent<<mantissa) | (fraction-(1<<mantissa));
}
static void put(void *p, size_t i, int dtype, float x) {
  if (dtype == 0) std::memcpy((char*)p+4*i,&x,4);
  else { uint16_t b = quantize(x,dtype==2); std::memcpy((char*)p+2*i,&b,2); }
}
static uint32_t rng_bits(uint32_t input) {
  // GF(2) linear bit propagation, rather than wordwise production xorshifts.
  unsigned bit[32], next[32];
  for (int i=0;i<32;++i) bit[i]=(input>>i)&1;
  const int shifts[] = {13,-17,5};
  for (int shift : shifts) {
    for (int i=0;i<32;++i) {
      int from=i-shift;
      next[i]=bit[i]^((from>=0 && from<32) ? bit[from] : 0);
    }
    for (int i=0;i<32;++i) bit[i]=next[i];
  }
  uint32_t result=0;
  for (int i=0;i<32;++i) result |= (uint32_t)bit[i]<<i;
  return result;
}
static void verify_rng(const void *p, size_t n, int dtype, uint32_t dim, uint32_t seed=1234) {
  float scale=1.f/std::sqrt((float)dim);
  for (size_t i=0;i<n;++i) {
    uint32_t r=rng_bits(seed^(uint32_t)i);
    // Float literal expression rounded at the source's two operation points.
    float u=std::ldexp((float)(r>>8),-24);
    float product=(scale-(-scale))*u;
    float expected=-scale+product;
    long double want=dtype==0 ? (long double)expected : decode(quantize(expected,dtype==2),dtype==2);
    expect(value(p,i,dtype)==want,"independent full RNG/quantized input mismatch");
  }
}
static void validate(int dtype, const void *p, const void *s, const float *pl, const float *sl,
                     const void *out, const float *lse, uint64_t n, uint32_t heads, uint32_t dim,
                     bool singular=false) {
  size_t rows=n*heads, size=rows*dim;
  Buffer ref(size*scalar_size(dtype));
  std::vector<float> rl(rows);
  source_cpu(dtype,ref.p,p,s,rl.data(),pl,sl,n,heads,dim);
  for (size_t row=0;row<rows;++row) {
    bool source_nan=std::isnan(rl[row]);
    if (singular && source_nan) {
      expect(std::isnan(lse[row]),"source singular LSE classification");
      for (uint32_t d=0;d<dim;++d) expect(std::isnan(value(out,row*dim+d,dtype)),"source singular output NaN");
      continue;
    }
    expect(std::isfinite(lse[row]) && std::fabs(lse[row]-rl[row])<=1e-3f,"source LSE tolerance/finite");
    expect(std::memcmp(lse+row,rl.data()+row,4)==0,"literal source LSE bits");
    // Independent two-state probability operator via log1p/logistic, LD only
    // in diagnostics. +inf is a source invalid-state sentinel, NOT dominance.
    long double a=pl[row], b=sl[row];
    if (std::isinf(a)) a=-std::numeric_limits<long double>::infinity();
    if (std::isinf(b)) b=-std::numeric_limits<long double>::infinity();
    long double w, math_lse;
    if (a>=b) { long double e=std::exp(b-a); w=1/(1+e); math_lse=a+std::log1p(e); }
    else { long double e=std::exp(a-b); w=e/(1+e); math_lse=b+std::log1p(e); }
    long double le=std::fabs((long double)lse[row]-math_lse);
    if (le>max_l) max_l=le;
    expect(le<=1e-3L,"independent logsumexp source epsilon");
    expect(w>=0 && w<=1,"convex weight range");
    for (uint32_t d=0;d<dim;++d) {
      size_t i=row*dim+d;
      long double actual=value(out,i,dtype), reference=value(ref.p,i,dtype);
      if (singular && std::isnan(reference)) { expect(std::isnan(actual),"0*infinite output preserves source NaN"); continue; }
      expect(std::isfinite(actual) && std::fabs(actual-reference)<=1e-3L,"source full actual output tolerance/finite");
      expect(std::memcmp((const char*)out+i*scalar_size(dtype),(const char*)ref.p+i*scalar_size(dtype),scalar_size(dtype))==0,
             "literal source output bits");
      long double pv=value(p,i,dtype), sv=value(s,i,dtype);
      long double ideal=sv+w*(pv-sv);
      long double err=std::fabs(actual-ideal);
      if (err>max_v) max_v=err;
      expect(err<=1e-3L,"independent convex combination source epsilon");
      expect(actual>=std::fmin(pv,sv)-1e-3L && actual<=std::fmax(pv,sv)+1e-3L,"convex output interval");
    }
  }
}
static void fixtures() {
  // Exhaust finite16bit encodings: production casts vs independent IEEE math.
  for (int dtype=1;dtype<3;++dtype) for (unsigned bits=0;bits<65536;++bits) {
    long double x=decode((uint16_t)bits,dtype==2);
    uint16_t b=(uint16_t)bits;
    float actual=read_scalar(&b,0,dtype);
    expect(std::isnan(x) ? std::isnan(actual) : actual==x,"exhaustive16bit decode");
    if (std::isfinite(x)) {
      if (dtype==2) expect(BFloat16((float)x).bits==b,"exhaustive BF16 roundtrip");
      else { _Float16 h=(_Float16)(float)x; uint16_t out; std::memcpy(&out,&h,2); expect(out==b,"exhaustive FP16 roundtrip"); }
    }
  }
  const float cast_values[]={0.f,-0.f,1.f,-1.f,1.00390625f,1.01171875f,1.00048828125f,
                             1.00146484375f,65504.f,65520.f,0x1p-24f,0x1p-25f,0x1p-126f,0x1p-133f};
  for (float x:cast_values) {
    expect(BFloat16(x).bits==quantize(x,true),"BF16 known RNE tie/subnormal/overflow");
    _Float16 h=(_Float16)x; uint16_t b; std::memcpy(&b,&h,2);
    expect(b==quantize(x,false),"FP16 known RNE tie/subnormal/overflow");
  }
  const int dims[]={8,16,24,128};
  for (int dtype=0;dtype<3;++dtype) for (int dim:dims) {
    uint64_t n=3; uint32_t heads=5; size_t rows=n*heads, size=rows*dim, bytes=size*scalar_size(dtype);
    Buffer p(bytes),s(bytes),out(bytes);
    std::vector<float> pl(rows),sl(rows),lse(rows);
    // Unequal seed and non-128-grid boundary; all source lanes/packs exercised.
    float scale=1.f/std::sqrt((float)dim);
    fill_data(p.p,size,-scale,scale,1234,dtype); verify_rng(p.p,size,dtype,dim,1234);
    fill_data(s.p,size,-scale,scale,98765,dtype); verify_rng(s.p,size,dtype,dim,98765);
    for (size_t row=0;row<rows;++row) { pl[row]=(float)((int)row-7)*.7f; sl[row]=(float)(7-(int)row)*.3f; }
    for (int variant=dtype==2?1:0;variant<2;++variant) for (int repeat=0;repeat<3;++repeat) {
      std::memset(out.p,0xff,bytes);
      for (float &x:lse) x=std::numeric_limits<float>::quiet_NaN();
      merge_states(dtype,variant,out.p,p.p,s.p,lse.data(),pl.data(),sl.data(),n,heads,dim);
      validate(dtype,p.p,s.p,pl.data(),sl.data(),out.p,lse.data(),n,heads,dim);
      // Optional LSE stores must not affect output.
      merge_states(dtype,variant,out.p,p.p,s.p,nullptr,pl.data(),sl.data(),n,heads,dim);
      validate(dtype,p.p,s.p,pl.data(),sl.data(),out.p,lse.data(),n,heads,dim);
    }
  }
  const float inf=std::numeric_limits<float>::infinity(), nan=std::numeric_limits<float>::quiet_NaN();
  const float a[]={inf,-inf,inf,-inf,inf,nan,0,1000,-1000,0};
  const float b[]={inf,-inf,-inf,inf,0,0,nan,-1000,-1000,0};
  for (int dtype=0;dtype<3;++dtype) {
    Buffer p(10*8*scalar_size(dtype)),s(10*8*scalar_size(dtype)),out(10*8*scalar_size(dtype));
    float pl[10],sl[10],lse[10];
    for (int row=0;row<10;++row) {
      pl[row]=a[row]; sl[row]=b[row];
      for (int d=0;d<8;++d) { put(p.p,row*8+d,dtype,.03125f+d*.001f); put(s.p,row*8+d,dtype,-.03125f-d*.001f); }
    }
    put(p.p,4*8,dtype,inf); // invalid-prefix scale0 still multiplies Inf: NaN.
    for (int variant=dtype==2?1:0;variant<2;++variant) {
      merge_states(dtype,variant,out.p,p.p,s.p,lse,pl,sl,10,1,8);
      validate(dtype,p.p,s.p,pl,sl,out.p,lse,10,1,8,true);
      for (int row=0;row<4;++row) expect(std::isnan(lse[row]),"known both-invalid source singularity");
      expect(std::isnan(lse[5]) && std::isnan(lse[6]),"source NaN LSE propagation");
      expect(std::isnan(value(out.p,4*8,dtype)),"source 0 times Inf output NaN retained");
      std::printf("singular dtype=%d variant=%d both-invalid=NaN single-invalid=finite NaN-input=NaN (not silently corrected)\n",dtype,variant);
    }
  }
}
struct View { std::string file; size_t bytes; };
static void read_view(const std::string &root,const View &view,void *p,size_t bytes) {
  expect(view.bytes==bytes,"actual view length");
  std::ifstream f(root+"/"+view.file,std::ios::binary);
  if (!f.read((char*)p,bytes)) throw std::runtime_error("capture read/length");
}
static void capture(const std::string &root,uint64_t n,uint32_t heads,uint32_t dim) {
  std::ifstream meta(root+"/observations.tsv");
  if (!meta) throw std::runtime_error("missing observations");
  std::map<std::string,View> views;
  std::string line;
  while (std::getline(meta,line)) {
    std::istringstream in(line); uint64_t tn; uint32_t th,td; int type;
    std::string stage,field,file,proof; size_t bytes;
    if (!(in>>tn>>th>>td>>type>>stage>>field>>file>>bytes>>proof)) throw std::runtime_error("bad descriptor");
    if (tn==n && th==heads && td==dim) {
      expect(proof=="whole-actual-byte-checked","actual full comparison receipt");
      std::string key=std::to_string(type)+"/"+stage+"/"+field;
      expect(!views.count(key),"unique actual state view");
      views[key]={file,bytes};
    }
  }
  size_t rows=n*heads,size=rows*dim;
  expect(views.size()==32,"all32 actual typed input/warm/final tensor views");
  for (int dtype=0;dtype<3;++dtype) {
    size_t bytes=size*scalar_size(dtype);
    Buffer p(bytes),s(bytes),out(bytes);
    std::vector<float> pl(rows),sl(rows),lse(rows);
    std::string key=std::to_string(dtype)+"/";
    read_view(root,views.at(key+"input/prefix"),p.p,bytes);
    read_view(root,views.at(key+"input/suffix"),s.p,bytes);
    read_view(root,views.at(key+"input/prefix-lse"),pl.data(),rows*4);
    read_view(root,views.at(key+"input/suffix-lse"),sl.data(),rows*4);
    verify_rng(p.p,size,dtype,dim); verify_rng(s.p,size,dtype,dim);
    verify_rng(pl.data(),rows,0,dim); verify_rng(sl.data(),rows,0,dim);
    for (int variant=dtype==2?1:0;variant<2;++variant) for (const char *phase:{"warm","timed"}) {
      std::string stage=std::string(phase)+std::to_string(variant);
      read_view(root,views.at(key+stage+"/output"),out.p,bytes);
      read_view(root,views.at(key+stage+"/lse"),lse.data(),rows*4);
      validate(dtype,p.p,s.p,pl.data(),sl.data(),out.p,lse.data(),n,heads,dim);
      std::printf("actual dtype=%d stage=%s values=%zu lse=%zu PASS source+independent\n",dtype,stage.c_str(),size,rows);
    }
  }
}
int main(int argc,char **argv) {
  try {
    if (argc==1) fixtures();
    else if (argc==6 && std::string(argv[1])=="--capture") {
      uint64_t n=std::strtoull(argv[3],nullptr,10); uint32_t h=std::strtoul(argv[4],nullptr,10),d=std::strtoul(argv[5],nullptr,10);
      if (!n || !h || !d || n>SIZE_MAX/h || n*h>SIZE_MAX/d/4) throw std::runtime_error("invalid capture shape");
      capture(argv[2],n,h,d);
    } else throw std::runtime_error("usage check [--capture DIR N H D]");
    std::printf("PASS assertions=%llu max_abs_operator=%.21Lg max_abs_lse=%.21Lg production_calls=%llu,%llu,%llu,%llu,%llu\n",checks,max_v,max_l,
                (unsigned long long)call_count(0,0),(unsigned long long)call_count(0,1),(unsigned long long)call_count(1,0),
                (unsigned long long)call_count(1,1),(unsigned long long)call_count(2,1));
    return 0;
  } catch (const std::exception &e) { std::fprintf(stderr,"FAIL %s assertions=%llu\n",e.what(),checks); return 1; }
}
