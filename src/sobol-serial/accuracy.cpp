// Diagnostic-only polynomial-series and random-access Gray-code validation.
#include "sobol.h"
#include "sobol_gpu.h"
#include "sobol_gold.h"
#include "sobol_primitives.h"
#include <vector>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <limits>
#include <array>

static uint64_t checks=0;
static void require(bool yes,const char *what) {
  ++checks; if(!yes) {fprintf(stderr,"FAIL %s at%llu\n",what,(unsigned long long)checks);std::exit(1);}
}
// Independent truncated formal power series inversion overGF(2).
// D(z)=Q(z)/(1+U(z)); expand Q*(1+U+U²+...) todegree31.
// Unlike source direction recurrence, each pass convolves a whole polynomial.
static std::array<uint32_t,32> math_directions(unsigned dim) {
  std::array<uint32_t,32> result{},term{},next{},initial{};
  if(dim==0) {
    for(unsigned k=0;k<32;++k) result[k]=uint32_t(1)<<(31-k);
    return result;
  }
  const primitive &p=sobol_primitives[dim]; unsigned degree=p.degree;
  require(degree>=1 && degree<=17,"primitive degree");
  for(unsigned i=0;i<degree;++i) {
    require(p.m[i]<(uint32_t(1)<<(i+1)),"bounded source primitive numerator");
    initial[i]=p.m[i]<<(31-i);
  }
  for(unsigned i=0;i<degree;++i) {
    term[i]=initial[i];
    for(unsigned j=1;j<=i;++j)
      if((p.a>>(degree-1-j))&1) term[i]^=initial[i-j];
  }
  result=term;
  for(unsigned power=1;power<32;++power) {
    next.fill(0);
    for(unsigned k=0;k<32;++k) {
      for(unsigned j=1;j<degree && j<=k;++j)
        if((p.a>>(degree-1-j))&1) next[k]^=term[k-j];
      if(k>=degree) next[k]^=term[k-degree]^(term[k-degree]>>degree);
    }
    for(unsigned k=0;k<32;++k) result[k]^=next[k];
    term=next;
  }
  return result;
}
static float math_value(uint32_t vector,const std::array<uint32_t,32> &dirs) {
  uint32_t gray=vector^(vector>>1), value=0;
  for(unsigned bit=0;gray;++bit,gray>>=1) if(gray&1) value^=dirs[bit];
  return (float)std::ldexp((long double)value,-32);
}
static void all_directions() {
  std::vector<unsigned> dirs(10200*32);
  initSobolDirectionVectors(10200,dirs.data());
  for(unsigned d=0;d<10200;++d) {
    const auto expected=math_directions(d);
    for(unsigned k=0;k<32;++k) require(dirs[32*d+k]==expected[k],"all326400polynomial direction words");
  }
  unsigned even=0,standard_even=0;
  for(unsigned d=1;d<10200;++d)
    for(unsigned i=0;i<sobol_primitives[d].degree;++i)
      if(!(sobol_primitives[d].m[i]&1)) {++even;if(d<1000)++standard_even;}
  // Immutable original OMP AND CUDA data have22 even numerators. This is
  // reported separately: source-polynomial arithmetic passes do not certify
  // a valid Sobol digital net for every original dimension.
  require(even==22 && standard_even==2,"original table anomaly provenance");
  for(unsigned d:{446u,626u}) {
    auto dirs=math_directions(d);
    unsigned count=d==446?2048:4096;
    std::vector<float> values(count);
    for(unsigned i=0;i<count;++i) values[i]=math_value(i,dirs);
    std::sort(values.begin(),values.end());
    require(std::unique(values.begin(),values.end())-values.begin()==count/2,
            "original dimension447/627 dyadic degeneracy explicitly exposed");
  }
  printf("SOURCE QUALITY LIMIT:22 even initial numerators/2 in original1000dims; dimension447 has1024/2048unique draws and627 has2048/4096, not valid nonsingular dyadic net\n");
}
static void fixtures() {
  all_directions();
  unsigned cases=0;
  for(int n:{1,2,3,7,31,127,128,129,255,257,16383,16384,16385})
    for(int d:{1,2,95,96,97}) {
      std::vector<unsigned>dirs(d*32);
      std::vector<float>out((size_t)n*d+2,-99.f),gold((size_t)n*d);
      initSobolDirectionVectors(d,dirs.data());sobolCPU(n,d,dirs.data(),gold.data());
      for(int reps:{1,3}) {
        sobolGPU(reps,n,d,dirs.data(),out.data()+1);
        require(out.front()==-99.f && out.back()==-99.f,"kernel output canaries");
        for(int dim=0;dim<d;++dim) {
          auto math=math_directions(dim);
          for(int i=0;i<n;++i) {
            size_t index=(size_t)dim*n+i;
            require(out[index+1]==gold[index],"actual entire original CPU gold");
            require(out[index+1]==math_value(i,math),"independent randomaccess Gray polynomial");
            require(out[index+1]>=0 && out[index+1]<=1 && std::isfinite(out[index+1]),"finite Q0.32 float");
          }
        }
        ++cases;
      }
    }
  const float known[]={0,.5f,.75f,.25f,.375f,.875f,.625f,.125f};
  std::array<uint32_t,32> first=math_directions(0);
  for(unsigned i=0;i<8;++i) require(math_value(i,first)==known[i],"known firstdimension sequence");
  for(unsigned d:{0u,1u,94u,95u,999u,10199u}) {
    auto dirs=math_directions(d);
    for(unsigned m=1;m<=10;++m) {
      unsigned count=1u<<m;std::vector<bool> bins(count);
      for(unsigned i=0;i<count;++i) {
        unsigned b=(unsigned)(math_value(i,dirs)*count);
        require(b<count && !bins[b],"onepoint eachdyadic bin");
        bins[b]=true;
      }
    }
  }
  printf("PASS %u full-source/math fixture cases checks=%llu/all10200polynomial directions\n",cases,(unsigned long long)checks);
}
static void actual(const char *path) {
  FILE *f=fopen(path,"rb"),*g=fopen(path,"rb");require(f && g,"open snapshot");
  uint32_t h[8]; require(fread(h,sizeof(h),1,f)==1,"snapshot header");
  require(h[0]==0x534f4231 && h[1]==1 && h[5]==4 && h[6]==32 && h[7]==0,"snapshot schema");
  unsigned n=h[2],d=h[3],repeat=h[4];
  require(n>0 && d>0 && d<=10200 && repeat>0 && (uint64_t)n*d<=INT32_MAX,"snapshot dimensions");
  std::vector<unsigned>dirs(d*32);
  require(fread(dirs.data(),sizeof(unsigned),dirs.size(),f)==dirs.size(),"all actual directions");
  uint64_t output_start=32+uint64_t(d)*32*4, gold_start=output_start+uint64_t(n)*d*4;
  require(fseek(g,(long)gold_start,SEEK_SET)==0,"gold seek");
  std::vector<float>out(n),gold(n);
  for(unsigned dim=0;dim<d;++dim) {
    auto math=math_directions(dim);
    for(unsigned k=0;k<32;++k) require(dirs[dim*32+k]==math[k],"actual independent directions");
    require(fread(out.data(),4,n,f)==n && fread(gold.data(),4,n,g)==n,"all actual output and gold");
    for(unsigned i=0;i<n;++i) {
      require(out[i]==gold[i],"all actual native original CPU gold");
      require(out[i]==math_value(i,math),"all actual independent Gray/polynomial");
      require(std::isfinite(out[i]) && out[i]>=0 && out[i]<=1,"all actual finite Q0.32");
    }
  }
  require(fgetc(g)==EOF,"exact snapshot byte length");
  fclose(f);fclose(g);
  printf("PASS actual vectors=%u dimensions=%u repetitions=%u all%llu values originalgold+independentGray/polynomial exact; checks=%llu\n",
         n,d,repeat,(unsigned long long)n*d,(unsigned long long)checks);
}
int main(int argc,char **argv) {
  if(argc==1) fixtures();
  else if(argc==2) actual(argv[1]);
  else return 1;
}
