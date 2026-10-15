// Offline full-actual-array validation. No production driver, generator,
// mulfp, score_compute or score_reduce included or called.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <climits>
#include "source_cpu.h"
static uint64_t checks=0,rng_draws=0,normal_draws=0;
static void need(bool ok,const char *label) {
  ++checks;if(!ok){fprintf(stderr,"FAIL check%llu: %s\n",(unsigned long long)checks,label);exit(1);}
}
static uint64_t z=1,w=1;
static uint independent_random() {
  z=(36969*(z%65536)+z/65536)%UINT64_C(4294967296);
  w=(18000*(w%65536)+w/65536)%UINT64_C(4294967296);
  ++rng_draws;return uint((z*65536+w)%UINT64_C(4294967296));
}
static uint independent_length() {
  for(;;) {
    long double x=2.L*rand()/RAND_MAX-1,y=2.L*rand()/RAND_MAX-1;
    normal_draws+=2;long double radius=x*x+y*y;
    if(radius<=0||radius>1)continue;
    int length=int(x*sqrtl(-2*logl(radius)/radius)*100+350);
    return length<10?10:length;
  }
}
static uint packed_word() {
  uint id=independent_random()%16777215;
  uint f=independent_random()%254+1;return id*256+f;
}
int main(int argc,char **argv) {
  if(argc!=2){fprintf(stderr,"Usage: %s actual.state\n",argv[0]);return 2;}
  FILE *f=fopen(argv[1],"rb");if(!f){perror(argv[1]);return 2;}
  need(sizeof(uint)==4&&sizeof(ulong)==8,"original LP64 ABI");
  char magic[8];uint h[6];need(fread(magic,8,1,f)==1&&!memcmp(magic,"CSCORE1",8),"state magic");
  need(fread(h,sizeof(h),1,f)==1,"state header");
  uint docs=h[0],terms=h[1],unpadded=h[2],repeat=h[3],groups=terms/128;
  need(docs>0&&repeat>0&&terms%128==0&&uint64_t(docs)*128<=terms&&unpadded<=terms,"original shape bounds");
#define READ(type,name,count) std::vector<type> name(count);need(fread(name.data(),sizeof(type),(count),f)==size_t(count),"full actual array " #name)
  READ(uint,length,docs);READ(uint,start,docs);READ(uint,items,docs);
  READ(ulong,info,docs);READ(ulong,score,docs);READ(uint,high,groups);READ(uint,low,groups);
  READ(uint,bloom,16384);READ(ulong,weights,16777216);
  READ(uint,a,terms/2);READ(uint,b,terms/2);
#undef READ
  need(fgetc(f)==EOF,"no missing/extra actual fields");fclose(f);
  srand(2);uint64_t prefix=0,sumlength=0;
  for(uint d=0;d<docs;++d) {
    uint expected=independent_length(),padded=(expected+127)/128*128;
    need(length[d]==expected,"independent long-double Gaussian document length");
    need(start[d]==prefix/2&&items[d]==padded/128,"actual start/count/padding every document");
    need(info[d]==((prefix/128)<<32|((prefix+padded)/128-1)),"inclusive packed docInfo every document");
    prefix+=padded;sumlength+=expected;
  }
  need(prefix==terms&&sumlength==unpadded,"exact full original corpus dimensions");
  for(uint d=0;d<docs;++d) {
    uint first=start[d],n=length[d];
    for(uint j=0;j<n/2;++j){need(a[first+j]==packed_word(),"all stream1 MWC words/order/frequencies");
      need(b[first+j]==packed_word(),"all stream2 MWC words/order/frequencies");}
    if(n%2)need(a[first+n/2]==packed_word(),"odd final word only stream1");
    uint slots=items[d]*64;
    for(uint j=(n+1)/2;j<slots;++j)need(a[first+j]==UINT_MAX,"every stream1 padding sentinel");
    for(uint j=n/2;j<slots;++j)need(b[first+j]==UINT_MAX,"every stream2 padding sentinel");
  }
  std::vector<unsigned char> member(16777216,0),bits(524288,0);
  uint duplicates=0;
  for(uint j=0;j<16384;++j){uint id=independent_random()%16777216;
    duplicates+=member[id]!=0;member[id]=1;bits[id/32]=1;bits[id%524288]=1;}
  need(z==h[4]&&w==h[5],"exact final independent MWC states/draw count");
  for(uint j=0;j<16777216;++j)need(weights[j]==(member[j]?10UL:0UL),"every dictionary weight/profile membership");
  for(uint j=0;j<16384;++j){uint expected=0;
    for(uint k=0;k<32;++k)if(bits[j*32+k])expected+=uint(UINT64_C(1)<<k);
    need(bloom[j]==expected,"all Bloom words independent bit-set reconstruction");}
  uint64_t accesses=0,falsies=0,realwords=0;
  for(uint group=0;group<groups;++group){ulong sum=0;
    for(uint j=0;j<64;++j)for(int dim=0;dim<2;++dim) {
      uint entry=dim?b[group*64+j]:a[group*64+j];if(entry==UINT_MAX)continue;
      ++realwords;uint id=entry/256,freq=entry%256;
      // Independent dictionary score has NO Bloom filtering or source mulfp.
      if(member[id])sum+=10UL*freq;
      if(bits[id/32]&&bits[id%524288]){++accesses;if(!member[id])++falsies;}
    }
    need(high[group]==sum/UINT64_C(4294967296)&&low[group]==sum%UINT64_C(4294967296),"every actual group high/low vs direct mathematical dictionary score");
  }
  need(realwords==unpadded,"all and only logical real words scored");
  for(uint d=0;d<docs;++d){ulong expected=0;
    for(uint j=0;j<(length[d]+1)/2;++j){uint e=a[start[d]+j];if(member[e/256])expected+=10UL*(e%256);}
    for(uint j=0;j<length[d]/2;++j){uint e=b[start[d]+j];if(member[e/256])expected+=10UL*(e%256);}
    need(score[d]==expected,"every actual document vs independent unpadded direct membership sum");}
  std::vector<uint> rh(groups),rl(groups);std::vector<ulong> rs(docs);
  source_cpu::compute(a.data(),b.data(),weights.data(),weights.data(),bloom.data(),rh.data(),rl.data(),groups);
  source_cpu::reduction(info.data(),rh.data(),rl.data(),rs.data(),docs);
  for(uint j=0;j<groups;++j)need(rh[j]==high[j]&&rl[j]==low[j],"every actual partial vs literal CUDA CPU body");
  for(uint d=0;d<docs;++d)need(rs[d]==score[d],"every actual document vs literal CUDA CPU reduction");
  printf("Independent counters: %llu %llu\n",(unsigned long long)accesses,(unsigned long long)falsies);
  printf("PASS %llu full-actual-array source/math checks; docs=%u padded=%u real=%u groups=%u repeat=%u MWCdraws=%llu normaldraws=%llu duplicates=%u\n",
    (unsigned long long)checks,docs,terms,unpadded,groups,repeat,(unsigned long long)rng_draws,(unsigned long long)normal_draws,duplicates);
}
