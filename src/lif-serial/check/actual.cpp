#include "models.h"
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
  require(argc==2,"usage: actual CAPTURE_DIRECTORY"); std::string dir=argv[1];
  Mapping shape(dir+"/shape.i32"),params(dir+"/params.f32"),encode(dir+"/encode.f32"),
    bias(dir+"/bias.f32"),gain(dir+"/gain.f32"),iv(dir+"/initial-voltage.f32"),ir(dir+"/initial-reftime.f32"),
    v(dir+"/voltage.f32"),r(dir+"/reftime.f32"),s(dir+"/spikes.f32"),
    cv(dir+"/source-voltage.f32"),cr(dir+"/source-reftime.f32"),cs(dir+"/source-spikes.f32");
  require(shape.bytes==12 && params.bytes==12,"shape and parameters");
  auto *dims=static_cast<const int32_t*>(shape.data); int per=dims[0],items=dims[1],steps=dims[2];
  require(per>0 && items>0 && steps>0,"positive source shape");
  size_t count=static_cast<size_t>(per)*items;
  require(encode.bytes==static_cast<size_t>(items)*4 && bias.bytes==static_cast<size_t>(per)*4 && gain.bytes==bias.bytes,"complete static source arrays");
  for(size_t bytes:{iv.bytes,ir.bytes,v.bytes,r.bytes,s.bytes,cv.bytes,cr.bytes,cs.bytes}) require(bytes==count*4,"complete neuron state arrays");
  float dt=params.floats()[0],tau=params.floats()[1],ref=params.floats()[2];
  require(bits(dt)==bits(0.1f) && tau==10 && ref==2,"actual original physical parameters");
  Rng rng(123); uint64_t draws=0;
  for(int i=0;i<items;++i) { require(bits(encode.floats()[i])==bits(unit(rng.next())),"all encode RNG bits"); ++draws; }
  for(size_t i=0;i<count;++i) {
    float expected=round32(1.0+unit(rng.next())); ++draws;
    require(bits(iv.floats()[i])==bits(expected),"all initial-voltage RNG bits");
    expected=round32(static_cast<double>(rng.next()%5)/10); ++draws;
    require(bits(ir.floats()[i])==bits(expected),"all initial-refclock RNG bits");
  }
  for(int i=0;i<per;++i) {
    require(bits(bias.floats()[i])==bits(unit(rng.next())),"all bias RNG bits"); ++draws;
    float expected=round32(static_cast<double>(unit(rng.next()))+0.5); ++draws;
    require(bits(gain.floats()[i])==bits(expected),"all gain RNG bits");
  }
  require(memcmp(v.data,cv.data,v.bytes)==0 && memcmp(r.data,cr.data,r.bytes)==0 &&
          memcmp(s.data,cs.data,s.bytes)==0,"all actual original-CPU voltage/refclock/spike bits");
  Prescribed32 prescribed(dt,tau,ref); RealModel real(dt,tau,ref);
  uint64_t predictedEvents=0,realEvents=0,eventBranchDifferences=0,transientNonfinite=0;
  uint64_t finalSpikeCount=0,finalRealSpikeDisagreements=0;
  long double maxVError=0,maxRError=0;
  float minR=0,maxR=0;
  for(size_t i=0;i<count;++i) {
    size_t ni=i%static_cast<size_t>(per),item=i/static_cast<size_t>(per);
    float current=prescribed.current(bias.floats()[ni],gain.floats()[ni],encode.floats()[item]);
    long double realCurrent=static_cast<long double>(bias.floats()[ni])+static_cast<long double>(gain.floats()[ni])*encode.floats()[item];
    State32 p{iv.floats()[i],ir.floats()[i],0};
    RealState q{p.v,p.r,false};
    // TEST-ONLY per-neuron mathematical trajectory. Production remains source
    // step-outer/neuron-inner; no benchmarking work is reordered/skipped/cached.
    for(int t=0;t<steps;++t) {
      p=prescribed.advance(p,current); q=real.advance(q,realCurrent);
      predictedEvents+=p.spike!=0; realEvents+=q.spike;
      eventBranchDifferences+=(p.spike!=0)!=q.spike;
      transientNonfinite+=!std::isfinite(p.v) || !std::isfinite(p.r);
    }
    require(bits(v.floats()[i])==bits(p.v) && bits(r.floats()[i])==bits(p.r) && bits(s.floats()[i])==bits(p.spike),"every actual final state matches full prescribed FP32 trajectory");
    require(std::isfinite(p.v) && std::isfinite(p.r) && p.v>=0 && p.v<=1 && (p.spike==0 || p.spike==prescribed.inverse),"finite final source dynamics/reset/amplitude");
    require(std::isfinite(q.v) && std::isfinite(q.r),"finite independent analytic trajectory");
    maxVError=std::max(maxVError,std::fabs(static_cast<long double>(p.v)-q.v));
    maxRError=std::max(maxRError,std::fabs(static_cast<long double>(p.r)-q.r));
    minR=std::min(minR,p.r); maxR=std::max(maxR,p.r);
    finalSpikeCount+=p.spike!=0; finalRealSpikeDisagreements+=(p.spike!=0)!=q.spike;
  }
  printf("{\"status\":\"PASS\",\"neurons_per_item\":%d,\"num_items\":%d,\"num_steps\":%d,"
         "\"neurons_checked\":%zu,\"final_fields_bitchecked\":%llu,\"raw_RNG_draws_checked\":%llu,"
         "\"all_original_CPU_state_bits_equal\":true,\"all_prescribed32_final_state_bits_equal\":true,"
         "\"native_spike_reftime_tolerance_unchanged\":0.1,\"final_spikes\":%llu,"
         "\"predicted32_total_events\":%llu,\"real_analytic_total_events\":%llu,"
         "\"analytic_vs_FP32_event_branch_differences\":%llu,\"analytic_vs_FP32_final_spike_disagreements\":%llu,"
         "\"source_model_nonfinite_intermediate_states\":%llu,\"max_final_voltage_error_vs_real\":%.18Lg,"
         "\"max_final_reftime_error_vs_real\":%.18Lg,\"min_final_reftime\":%.9g,\"max_final_reftime\":%.9g}\n",
         per,items,steps,count,static_cast<unsigned long long>(count)*3,static_cast<unsigned long long>(draws),
         static_cast<unsigned long long>(finalSpikeCount),static_cast<unsigned long long>(predictedEvents),
         static_cast<unsigned long long>(realEvents),static_cast<unsigned long long>(eventBranchDifferences),
         static_cast<unsigned long long>(finalRealSpikeDisagreements),static_cast<unsigned long long>(transientNonfinite),
         maxVError,maxRError,minR,maxR);
}
