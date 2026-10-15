// Independent dense Dijkstra, triangle certificates, recursive split witnesses.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <stdexcept>
#include <climits>
#include "kernels.h"
static uint64_t checks=0;
static void need(bool ok,const char *what) {++checks;if(!ok)throw std::runtime_error(what);}
static std::vector<uint32_t> independent_rand(unsigned count,unsigned seed=2) {
  // glibc2.39 TYPE3 mathematical recurrence, not rand()/random_r() calls.
  std::vector<uint32_t> r(size_t(count)+344);r[0]=seed?seed:1;
  for(unsigned i=1;i<31;++i)r[i]=uint64_t(r[i-1])*16807%2147483647;
  for(unsigned i=31;i<34;++i)r[i]=r[i-31];
  for(size_t i=34;i<r.size();++i)r[i]=r[i-31]+r[i-3];
  std::vector<uint32_t> result(count);
  for(unsigned i=0;i<count;++i)result[i]=r[size_t(344)+i]>>1;
  return result;
}
static uint64_t witness(const unsigned *a,const unsigned *d,const unsigned *p,unsigned n,unsigned s,unsigned t,
                        std::vector<unsigned char> &color,std::vector<uint64_t> &cost,unsigned depth) {
  size_t index=size_t(s)*n+t;
  if(color[index]==2)return cost[index];
  need(color[index]!=1&&depth<=n,"source intermediate split witness cycle/depth");
  color[index]=1;unsigned k=p[index];need(k<n,"source split vertex range");
  if(k==s) {cost[index]=a[index];need(cost[index]==d[index],"source-row sentinel is original direct-edge leaf");}
  else {
    need(k!=t,"source split cannot be destination");
    unsigned left=p[size_t(s)*n+k],right=p[size_t(k)*n+t];
    need((left==s||left<k)&&(right==k||right<k),"strictly decreasing split labels certify termination");
    cost[index]=witness(a,d,p,n,s,k,color,cost,depth+1)+witness(a,d,p,n,k,t,color,cost,depth+1);
    need(cost[index]==d[index],"actual original-edge recursive witness total equals shortest distance");
  }
  color[index]=2;return cost[index];
}
static void math(const unsigned *a,const unsigned *d,const unsigned *p,unsigned n,uint64_t infinity=UINT64_MAX/4) {
  uint64_t dijkstra_cells=0,triangles=0,witnesses=0,unreachable=0;unsigned max_distance=0;
  std::vector<uint64_t> distance(n),cost(size_t(n)*n);
  std::vector<unsigned char> visited(n),color(size_t(n)*n);
  for(unsigned source=0;source<n;++source) {
    std::fill(distance.begin(),distance.end(),infinity);std::fill(visited.begin(),visited.end(),0);
    distance[source]=0;
    for(unsigned step=0;step<n;++step) {
      unsigned best=n;
      for(unsigned v=0;v<n;++v)if(!visited[v]&&(best==n||distance[v]<distance[best]))best=v;
      if(best==n||distance[best]>=infinity)break;
      visited[best]=1;
      for(unsigned v=0;v<n;++v)if(a[size_t(best)*n+v]<infinity) {
        uint64_t candidate=distance[best]+a[size_t(best)*n+v];
        if(candidate<distance[v])distance[v]=candidate;
      }
    }
    for(unsigned v=0;v<n;++v) {
      size_t i=size_t(source)*n+v;
      need(uint64_t(d[i])==distance[v],"all-pairs independent Dijkstra exact");++dijkstra_cells;
      need(d[i]<=a[i],"shortest distance <= actual directed direct edge");
      if(source==v)need(d[i]==0,"zero diagonal nonnegative shortest paths");
      max_distance=std::max(max_distance,d[i]);
      if(distance[v]<infinity) {
        need(witness(a,d,p,n,source,v,color,cost,0)==distance[v],"actual source-encoded path witness");++witnesses;
      } else {need(p[i]==source,"disconnected row sentinel preserved");++unreachable;}
    }
  }
  for(unsigned k=0;k<n;++k)for(unsigned y=0;y<n;++y)for(unsigned x=0;x<n;++x) {
    need(uint64_t(d[size_t(y)*n+x])<=uint64_t(d[size_t(y)*n+k])+d[size_t(k)*n+x],"all exact triangle certificates");++triangles;
  }
  std::printf("math PASS Dijkstra_cells=%llu triangle_certificates=%llu original_edge_witnesses=%llu unreachable=%llu max_distance=%u\n",
    (unsigned long long)dijkstra_cells,(unsigned long long)triangles,(unsigned long long)witnesses,
    (unsigned long long)unreachable,max_distance);std::fflush(stdout);
}
static void fixtures() {
  // Exhaust all directed three-node graphs with off-diagonal weights0,1,2.
  for(unsigned code=0;code<729;++code) {
    unsigned a[9],d[11],p[11],rd[9],rp[9],value=code;
    for(unsigned y=0;y<3;++y)for(unsigned x=0;x<3;++x) {
      unsigned i=y*3+x;a[i]=y==x?0:value%3;if(y!=x)value/=3;
      d[1+i]=rd[i]=a[i];p[1+i]=rp[i]=y;
    }
    d[0]=d[10]=p[0]=p[10]=0xabcdef01U;
    floydWarshall(d+1,p+1,3);floydWarshallCPUReference(rd,rp,3);
    need(!std::memcmp(d+1,rd,36)&&!std::memcmp(p+1,rp,36),"exhaustive all distance/intermediate source bits");
    // Silence repeated fixture summaries, keep every actual certificate.
    math(a,d+1,p+1,3);
    need(d[0]==0xabcdef01U&&d[10]==0xabcdef01U&&p[0]==0xabcdef01U&&p[10]==0xabcdef01U,"matrix guards");
    unsigned beforeP[9];std::memcpy(beforeP,p+1,36);std::memcpy(d+1,a,36);
    floydWarshall(d+1,p+1,3);
    need(!std::memcmp(d+1,rd,36)&&!std::memcmp(p+1,beforeP,36),"fresh D reset/persistent P second physical closure");
  }
  constexpr unsigned inf=1000000;
  unsigned a[]={0,1,1,inf,inf,0,0,inf,inf,0,0,2,inf,inf,inf,0},d[16],p[16],rd[16],rp[16];
  std::memcpy(d,a,64);std::memcpy(rd,a,64);
  for(unsigned i=0;i<16;++i)p[i]=rp[i]=i/4;
  floydWarshall(d,p,4);floydWarshallCPUReference(rd,rp,4);
  need(!std::memcmp(d,rd,64)&&!std::memcmp(p,rp,64),"asymmetric disconnected zero/tie source exact");
  need(d[3]==3&&p[2]==0&&d[12]==inf,"known chain3, strict equal direct tie untouched, unreachable");
  math(a,d,p,4,inf);
  auto known=independent_rand(2,1);need(known[0]==1804289383U&&known[1]==846930886U,"known glibc seed1 fixtures");
  auto replay=independent_rand(4096);std::srand(2);
  for(unsigned value:replay)need(value==unsigned(std::rand()),"controlled actual glibc seed2 full recurrence");
  std::printf("fixtures PASS checks=%llu exhaustive_directed_zero_tie_graphs=729 disconnected_safe_sentinel=1000000 persistent_path=YES RNG=4096\n",(unsigned long long)checks);
}
static void read_exact(FILE *f,void *p,size_t n) {need(std::fread(p,1,n,f)==n,"actual capture truncation");}
static void validate(const char *path,bool fullmath) {
  FILE *f=std::fopen(path,"rb");need(f,"actual capture open");uint64_t h[9];read_exact(f,h,sizeof(h));
  need(h[0]==0x4657455649443031ULL&&h[1]==1&&h[2]>0&&h[3]>0&&h[3]<=32767&&h[4]>0&&h[5]>0&&h[6]==200&&h[7]==2,"capture header/domain");
  unsigned n=unsigned(h[3]);size_t cells=size_t(n)*n;need(h[8]==cells&&h[3]==(h[2]+h[5]-1)/h[5]*h[5],"source block shape rounding");
  std::vector<unsigned> raw(cells),a(cells),initialP(cells),d(cells),p(cells),rd(cells),rp(cells);
  read_exact(f,raw.data(),cells*4);read_exact(f,a.data(),cells*4);read_exact(f,initialP.data(),cells*4);
  read_exact(f,d.data(),cells*4);read_exact(f,p.data(),cells*4);
  uint64_t fields=3*cells;
  for(uint64_t i=0;i<h[4];++i) {
    uint64_t row[5];read_exact(f,row,sizeof(row));
    need(row[0]==i&&row[1]==cells&&row[2]==cells&&row[3]==2*cells&&row[4]==0,"all actual reset/persistence/postclosure fields checked before encoding");fields+=4*cells;
  }
  read_exact(f,rd.data(),cells*4);read_exact(f,rp.data(),cells*4);fields+=2*cells;
  int native=0;read_exact(f,&native,sizeof(native));need(native==1,"actual original native distance PASS");
  uint64_t end[4];read_exact(f,end,sizeof(end));
  need(end[0]==h[4]&&end[1]==fields&&end[2]==0&&end[3]==0x4657454e44303031ULL,"actual complete field/call counters");
  need(std::fgetc(f)==EOF,"capture exact EOF");std::fclose(f);
  auto replay=independent_rand(unsigned(cells));unsigned inputmax=0;
  for(size_t i=0;i<cells;++i) {
    unsigned y=unsigned(i/n),x=unsigned(i%n);
    need(raw[i]==replay[i],"every actual libc rand draw before diagonal overwrite");
    need(a[i]==(y==x?0:replay[i]%201)&&initialP[i]==y,"all actual directed initialization/row-sentinel fields");
    need(d[i]==rd[i]&&p[i]==rp[i],"all actual distance AND intermediate native CPU reference exact");
    inputmax=std::max(inputmax,a[i]);need(d[i]<=a[i],"source monotone200 bound");
  }
  need(inputmax<=200,"all source input200 bound implies all candidate sums<=400");
  if(fullmath)math(a.data(),d.data(),p.data(),n);
  std::printf("accuracy PASS nodes=%u iterations=%llu actual_RNG_draws=%llu source_distance_path_fields=%llu postclosure_observations=%llu all_field_observations=%llu candidate_evaluations=%llu independent_math=%d checks=%llu source_mismatch=0 exact_integer_domain_sum_bound=400 source_intermediate_NOT_nexthop no_GPU_undefined_path_parity\n",
    n,(unsigned long long)h[4],(unsigned long long)cells,(unsigned long long)(2*cells),
    (unsigned long long)(2*cells*h[4]),(unsigned long long)fields,
    (unsigned long long)(uint64_t(n)*n*n*h[4]),int(fullmath),(unsigned long long)checks);
}
int main(int argc,char **argv) {
  try {
    if(argc==2&&!std::strcmp(argv[1],"--fixtures"))fixtures();
    else if(argc==3&&(!std::strcmp(argv[1],"--validate")||!std::strcmp(argv[1],"--ledger")))
      validate(argv[2],!std::strcmp(argv[1],"--validate"));
    else {std::fprintf(stderr,"Usage: %s --fixtures | --validate ACTUAL | --ledger ACTUAL\n",argv[0]);return 1;}
    return 0;
  }catch(const std::exception &e) {std::fprintf(stderr,"accuracy FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 3;}
}
