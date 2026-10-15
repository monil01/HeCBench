#include "independent.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <string>

struct Mapping {
  int fd; size_t bytes; void *data;
  explicit Mapping(const std::string &path) {
    fd=open(path.c_str(),O_RDONLY); require(fd>=0,"open complete capture");
    struct stat st{}; require(fstat(fd,&st)==0 && st.st_size>0,"capture stat");
    bytes=static_cast<size_t>(st.st_size); data=mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
    require(data!=MAP_FAILED,"capture mmap");
  }
  ~Mapping() { munmap(data,bytes); close(fd); }
  const float *floats() const { return static_cast<const float*>(data); }
};

int main(int argc,char **argv) {
  if(argc==2 && std::string(argv[1])=="--rng-preflight") {
    // Exact complete original RNG stream prediction, NOT a native numeric run
    // and never reused as production input/result cache.
    const int n=20000000,m=256,c=n-m+1;
    OracleRng rng(123); unsigned minRaw=2147483647; uint64_t zeros=0;
    for(int i=0;i<n;++i) rng.next();
    for(int i=0;i<c;++i) rng.next();
    for(int i=0;i<c;++i) { unsigned raw=rng.next(); minRaw=std::min(minRaw,raw); zeros+=raw==0; }
    float hi[m],lo[m];
    for(float &v:hi) { uint32_t bits=normalizedBits(rng.next()); memcpy(&v,&bits,4); }
    for(float &v:lo) { uint32_t bits=normalizedBits(rng.next()); memcpy(&v,&bits,4); }
    int inversions=0; for(int i=0;i<m;++i) inversions+=lo[i]>hi[i];
    uint32_t bits=normalizedBits(minRaw); float minScale; memcpy(&minScale,&bits,4);
    printf("{\"status\":\"RNG-PREFLIGHT\",\"raw_draws\":60000002,\"zero_scales\":%llu,\"min_scale\":%.9g,\"inverted_bounds\":%d}\n",
           static_cast<unsigned long long>(zeros),minScale,inversions);
    return zeros?1:0;
  }
  require(argc==2,"usage: actual CAPTURE_DIRECTORY"); std::string dir=argv[1];
  Mapping shape(dir+"/shape.i32"),subject(dir+"/subject.f32"),avgs(dir+"/avgs.f32"),
    stds(dir+"/stds.f32"),lower(dir+"/lower.f32"),upper(dir+"/upper.f32"),
    result(dir+"/result.f32"),source(dir+"/source-reference.f32");
  require(shape.bytes==12,"three original CLI shape fields");
  auto *dims=static_cast<const int32_t*>(shape.data); int m=dims[0],n=dims[1],repeat=dims[2];
  require(m>0 && n>=m && repeat>0,"valid shape"); int c=n-m+1;
  require(subject.bytes==static_cast<size_t>(n)*4 && lower.bytes==static_cast<size_t>(m)*4 &&
          upper.bytes==static_cast<size_t>(m)*4,"whole input/envelope sizes");
  for(size_t bytes:{avgs.bytes,stds.bytes,result.bytes,source.bytes})
    require(bytes==static_cast<size_t>(c)*4,"whole candidate array size");
  OracleRng rng(123); uint64_t rawDraws=0;
  auto certify=[&](const Mapping &map) {
    for(size_t i=0;i<map.bytes/4;++i) {
      require(floatBits(map.floats()[i])==normalizedBits(rng.next()),"every source input FP32 RNG bit"); ++rawDraws;
    }
  };
  certify(subject); certify(avgs); certify(stds); certify(upper); certify(lower);
  require(rawDraws==3ULL*static_cast<unsigned>(n)+2,"all original RNG draw count/order");
  require(memcmp(result.data,source.data,result.bytes)==0,"all actual source CPU output bits");
  uint64_t nonfinite=0,zeroScale=0,mathAbsOverNativeThreshold=0;
  int inverted=0;
  for(int i=0;i<m;++i) inverted+=lower.floats()[i]>upper.floats()[i];
  long double maxAbs=0,maxRelative=0,maxBoundUse=0;
  float minScale=1,maxOutput=0;
  for(int j=0;j<c;++j) {
    float scale=stds.floats()[j],actual=result.floats()[j];
    zeroScale+=scale==0; nonfinite+=!std::isfinite(actual);
    require(scale>0 && std::isfinite(actual) && actual>=0,"actual finite source domain (no source NaN-blind PASS)");
    minScale=std::min(minScale,scale); maxOutput=std::max(maxOutput,actual);
    auto model=mathematicalCost(subject.floats()+j,avgs.floats()[j],scale,lower.floats(),upper.floats(),m);
    long double error=std::fabs(static_cast<long double>(actual)-model.truth);
    require(error<=model.errorBound,"independent forward-rounding theorem for every actual candidate");
    maxAbs=std::max(maxAbs,error);
    if(model.truth>0) maxRelative=std::max(maxRelative,error/model.truth);
    if(model.errorBound>0) maxBoundUse=std::max(maxBoundUse,error/model.errorBound);
    mathAbsOverNativeThreshold+=error>1e-2L;
  }
  printf("{\"status\":\"PASS\",\"M\":%d,\"N\":%d,\"repeat\":%d,\"outputs_checked\":%d,"
         "\"raw_RNG_draws_checked\":%llu,\"all_source_bits_equal\":true,\"native_source_abs_tolerance\":0.01,"
         "\"source_nonfinite_outputs\":%llu,\"source_zero_scales\":%llu,\"inverted_envelope_coordinates\":%d,"
         "\"min_scale\":%.9g,\"max_output\":%.9g,\"max_abs_error_vs_real_math\":%.18Lg,"
         "\"max_relative_error_vs_real_math\":%.18Lg,\"max_forward_bound_utilization\":%.18Lg,"
         "\"real_math_abs_error_over_native_source_tolerance_count\":%llu}\n",
         m,n,repeat,c,static_cast<unsigned long long>(rawDraws),static_cast<unsigned long long>(nonfinite),
         static_cast<unsigned long long>(zeroScale),inverted,minScale,maxOutput,maxAbs,maxRelative,maxBoundUse,
         static_cast<unsigned long long>(mathAbsOverNativeThreshold));
}
