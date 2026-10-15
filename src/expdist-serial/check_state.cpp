// Offline checking of actual native dump. Never linked into main.
#include <math.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cassert>
static void check_float(const char*path){
  FILE*f=fopen(path,"rb");if(!f){perror(path);exit(1);}uint32_t h[5];
  assert(fread(h,sizeof(h),1,f)==1&&h[0]==0x45585031u&&h[3]==sizeof(float)&&h[1]>0&&h[4]>0);
  int n=h[1],gx=(n+127)/128,gy=(n+31)/32,groups=gx*gy;assert(h[2]==uint32_t(groups));
  float output;assert(fread(&output,sizeof(output),1,f)==1);
  std::vector<float>a(2*n),b(2*n),sa(n),sb(n),cost(groups);
  assert(fread(a.data(),sizeof(float),2*n,f)==size_t(2*n));assert(fread(b.data(),sizeof(float),2*n,f)==size_t(2*n));
  assert(fread(sa.data(),sizeof(float),n,f)==size_t(n));assert(fread(sb.data(),sizeof(float),n,f)==size_t(n));
  assert(fread(cost.data(),sizeof(float),groups,f)==size_t(groups));assert(fgetc(f)==EOF);fclose(f);
  for(int i=0;i<2*n;++i)assert(a[i]==1&&b[i]==0);
  for(int i=0;i<n;++i)assert(sa[i]==1&&sb[i]==1);
  float source_term=exp(float(-1)),source_total=0;long double exact_term=expl(-1.L),worst=0;uint64_t pairs=0;
  for(int by=0;by<gy;++by)for(int bx=0;bx<gx;++bx){
    float source_group=0;uint64_t local_pairs=0;
    for(int ty=0;ty<8;++ty)for(int tx=0;tx<32;++tx){float source_lane=0;
      for(int ti=0;ti<4;++ti)for(int tj=0;tj<4;++tj)if(bx*128+tx+ti*32<n&&by*32+ty+tj*8<n){source_lane+=source_term;++local_pairs;}
      source_group+=source_lane;
    }
    assert(memcmp(&source_group,&cost[by*gx+bx],sizeof(float))==0);
    assert(local_pairs==uint64_t(std::min(128,n-bx*128))*std::min(32,n-by*32));pairs+=local_pairs;
    long double expected=local_pairs*exact_term,error=fabsl(cost[by*gx+bx]-expected)/fmaxl(1,fabsl(expected));
    assert(error<=1e-3L);worst=fmaxl(worst,error);source_total+=source_group;
  }
  assert(pairs==uint64_t(n)*n&&memcmp(&source_total,&output,sizeof(float))==0);
  long double expected=pairs*exact_term,error=fabsl(output-expected)/fmaxl(1,fabsl(expected));assert(error<=1e-3L);
  printf("PASS actual sizeof=%zu size=%d repetitions=%u groups=%d pairs=%llu allrawinput/partial/output sourceexact; analytic rel=%Lg maxgroup=%Lg fixed1e-3\n",sizeof(float),n,h[4],groups,(unsigned long long)pairs,error,worst);
}
static void check_double(const char*path){
  FILE*f=fopen(path,"rb");if(!f){perror(path);exit(1);}uint32_t h[5];
  assert(fread(h,sizeof(h),1,f)==1&&h[0]==0x45585031u&&h[3]==sizeof(double)&&h[1]>0&&h[4]>0);
  int n=h[1],gx=(n+127)/128,gy=(n+31)/32,groups=gx*gy;assert(h[2]==uint32_t(groups));
  double output;assert(fread(&output,sizeof(output),1,f)==1);
  std::vector<double>a(2*n),b(2*n),sa(n),sb(n),cost(groups);
  assert(fread(a.data(),sizeof(double),2*n,f)==size_t(2*n));assert(fread(b.data(),sizeof(double),2*n,f)==size_t(2*n));
  assert(fread(sa.data(),sizeof(double),n,f)==size_t(n));assert(fread(sb.data(),sizeof(double),n,f)==size_t(n));
  assert(fread(cost.data(),sizeof(double),groups,f)==size_t(groups));assert(fgetc(f)==EOF);fclose(f);
  for(int i=0;i<2*n;++i)assert(a[i]==1&&b[i]==0);
  for(int i=0;i<n;++i)assert(sa[i]==1&&sb[i]==1);
  double source_term=exp(double(-1)),source_total=0;long double exact_term=expl(-1.L),worst=0;uint64_t pairs=0;
  for(int by=0;by<gy;++by)for(int bx=0;bx<gx;++bx){
    double source_group=0;uint64_t local_pairs=0;
    for(int ty=0;ty<8;++ty)for(int tx=0;tx<32;++tx){double source_lane=0;
      for(int ti=0;ti<4;++ti)for(int tj=0;tj<4;++tj)if(bx*128+tx+ti*32<n&&by*32+ty+tj*8<n){source_lane+=source_term;++local_pairs;}
      source_group+=source_lane;
    }
    assert(memcmp(&source_group,&cost[by*gx+bx],sizeof(double))==0);
    assert(local_pairs==uint64_t(std::min(128,n-bx*128))*std::min(32,n-by*32));pairs+=local_pairs;
    long double expected=local_pairs*exact_term,error=fabsl(cost[by*gx+bx]-expected)/fmaxl(1,fabsl(expected));
    assert(error<=1e-3L);worst=fmaxl(worst,error);source_total+=source_group;
  }
  assert(pairs==uint64_t(n)*n&&memcmp(&source_total,&output,sizeof(double))==0);
  long double expected=pairs*exact_term,error=fabsl(output-expected)/fmaxl(1,fabsl(expected));assert(error<=1e-3L);
  printf("PASS actual sizeof=%zu size=%d repetitions=%u groups=%d pairs=%llu allrawinput/partial/output sourceexact; analytic rel=%Lg maxgroup=%Lg fixed1e-3\n",sizeof(double),n,h[4],groups,(unsigned long long)pairs,error,worst);
}
int main(int argc,char**argv){if(argc!=3)return 2;check_float(argv[1]);check_double(argv[2]);}
