#include "independent.h"
#include "oracle_table.h"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <string>

struct Mapping {
  int fd; size_t size; void *data;
  explicit Mapping(const std::string &name) {
    fd=open(name.c_str(),O_RDONLY); oracleRequire(fd>=0,"open complete capture");
    struct stat st{}; oracleRequire(fstat(fd,&st)==0 && st.st_size>0,"capture stat");
    size=static_cast<size_t>(st.st_size);
    data=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
    oracleRequire(data!=MAP_FAILED,"capture map");
  }
  ~Mapping() { munmap(data,size); close(fd); }
};

int main(int argc,char **argv) {
  oracleRequire(argc==3,"usage: actual CAPTURE_DIRECTORY TRACEFILE");
  std::string dir=argv[1];
  Mapping initial(dir+"/initial.sparse.i32"),seq(dir+"/sequences.i32"),
          scores(dir+"/reference.i8"),final(dir+"/final.i32");
  oracleRequire(initial.size>=16,"initial header");
  auto *init=static_cast<const int32_t*>(initial.data);
  int s=init[0],penalty=init[1],repeats=init[2],block=init[3],n=s-1;
  oracleRequire(s>=17 && penalty>0 && repeats>0 && block>0 && n%block==0,"capture dimensions");
  size_t count=static_cast<size_t>(s)*s;
  oracleRequire(initial.size==16+static_cast<size_t>(s)*8,"whole sparse initial shape");
  oracleRequire(seq.size==static_cast<size_t>(n)*8,"whole sequence shape");
  oracleRequire(scores.size==count && final.size==count*4,"whole scores/final shape");
  auto *a=static_cast<const int32_t*>(seq.data), *b=a+n;
  auto *ref=static_cast<const int8_t*>(scores.data);
  auto *d=static_cast<const int32_t*>(final.data);
  OracleRng rng(7);
  for(int k=0;k<n;++k) oracleRequire(a[k]==static_cast<int>(rng.next()%10)+1,"every column RNG symbol");
  for(int k=0;k<n;++k) oracleRequire(b[k]==static_cast<int>(rng.next()%10)+1,"every row RNG symbol");
  for(int k=0;k<s;++k) {
    int64_t expected=-static_cast<int64_t>(k)*penalty;
    oracleRequire(init[4+k]==expected && init[4+s+k]==expected,"actual initial borders");
    oracleRequire(d[k]==expected && d[static_cast<size_t>(k)*s]==expected,"actual final borders");
    oracleRequire(ref[k]==0 && ref[static_cast<size_t>(k)*s]==0,"defined reference borders");
  }
  // Rolling-row independent longest path. Every full actual score and every
  // full actual result cell is consumed; no tile code or production helper used.
  std::vector<int64_t> previous(s),current(s);
  for(int j=0;j<s;++j) previous[j]=-static_cast<int64_t>(j)*penalty;
  int64_t minimum=0,maximum=0; uint64_t checked=2*s-1;
  for(int i=1;i<s;++i) {
    current[0]=-static_cast<int64_t>(i)*penalty;
    for(int j=1;j<s;++j) {
      size_t k=static_cast<size_t>(i)*s+j;
      oracleRequire(a[i-1]>=1 && a[i-1]<=10 && b[j-1]>=1 && b[j-1]<=10,"source alphabet");
      int score=oracle_blosum[a[i-1]][b[j-1]];
      oracleRequire(ref[k]==score,"every actual source substitution score");
      int64_t diagonal=previous[j-1]+score;
      int64_t insertion=current[j-1]-penalty;
      int64_t deletion=previous[j]-penalty;
      current[j]=std::max({diagonal,insertion,deletion});
      oracleRequire(d[k]==current[j],"every actual independent optimal cost");
      minimum=std::min(minimum,current[j]); maximum=std::max(maximum,current[j]); ++checked;
    }
    previous.swap(current);
  }
  oracleRequire(checked==count,"full matrix cell coverage");
  // Genuine Bellman-optimal traceback from the actual final cell. Independent
  // invariant, NOT used to replace the source's optional legacy traceback.
  int i=n,j=n; int64_t accumulated=0; uint64_t optimalSteps=0;
  while(i || j) {
    size_t k=static_cast<size_t>(i)*s+j;
    if(i && j && d[k]==static_cast<int64_t>(d[k-s-1])+ref[k]) {
      accumulated+=ref[k]; --i; --j;
    } else if(j && d[k]==static_cast<int64_t>(d[k-1])-penalty) {
      accumulated-=penalty; --j;
    } else if(i && d[k]==static_cast<int64_t>(d[k-s])-penalty) {
      accumulated-=penalty; --i;
    } else oracleRequire(false,"optimal path must have valid predecessor");
    ++optimalSteps;
  }
  oracleRequire(accumulated==d[count-1] && optimalSteps<=static_cast<uint64_t>(2*n),"optimal path score conservation");
  // Independently simulate original peculiar legacy tie semantics, compare
  // EVERY printed score, and quantify rather than hide Bellman violations.
  FILE *f=fopen(argv[2],"r"); oracleRequire(f!=nullptr,"trace open");
  char header[64]; oracleRequire(fgets(header,sizeof(header),f) &&
      strcmp(header,"print traceback value:\n")==0,"source trace header");
  auto nextValue=[&](int expected) {
    int value; oracleRequire(fscanf(f,"%d",&value)==1 && value==expected,"every literal source trace score");
  };
  i=n-1; j=n-1; nextValue(d[static_cast<size_t>(i)*s+j]);
  uint64_t legacySteps=0,legacyNonBellman=0;
  while(i || j) {
    oracleRequire(i>=0 && j>=0 && legacySteps<static_cast<uint64_t>(2*n),"source trace bounds/progress");
    size_t k=static_cast<size_t>(i)*s+j;
    int nw=(i && j)?d[k-s-1]:-999;
    int west=j?d[k-1]:-999, north=i?d[k-s]:-999;
    int candidateD=nw+ref[k],candidateW=west-penalty,candidateN=north-penalty;
    int v=std::max({candidateD,candidateW,candidateN});
    // Literal three sequential maps, not an else-if argmax replacement.
    if(v==candidateD) v=nw;
    if(v==candidateW) v=west;
    if(v==candidateN) v=north;
    nextValue(v);
    if(v==nw) {
      oracleRequire(i && j,"legacy invalid sentinel diagonal");
      if(d[k]!=static_cast<int64_t>(nw)+ref[k]) ++legacyNonBellman;
      --i; --j;
    } else if(v==west) {
      oracleRequire(j>0,"legacy invalid west");
      if(d[k]!=static_cast<int64_t>(west)-penalty) ++legacyNonBellman;
      --j;
    } else {
      oracleRequire(v==north && i>0,"legacy invalid north");
      if(d[k]!=static_cast<int64_t>(north)-penalty) ++legacyNonBellman;
      --i;
    }
    ++legacySteps;
  }
  int extra; oracleRequire(fscanf(f,"%d",&extra)==EOF && fclose(f)==0,"source trace no extra scores");
  printf("{\"status\":\"PASS\",\"dimension\":%d,\"penalty\":%d,\"timed_repeats\":%d,\"warmups\":100,"
         "\"full_cells_checked\":%zu,\"full_scores_checked\":%llu,\"RNG_draws_checked\":%d,"
         "\"optimal_score\":%d,\"optimal_path_steps\":%llu,\"legacy_trace_steps\":%llu,"
         "\"legacy_non_Bellman_steps\":%llu,\"min_interior_score\":%lld,\"max_interior_score\":%lld}\n",
         n,penalty,repeats,count,static_cast<unsigned long long>(n)*n,2*n,d[count-1],
         static_cast<unsigned long long>(optimalSteps),static_cast<unsigned long long>(legacySteps),
         static_cast<unsigned long long>(legacyNonBellman),static_cast<long long>(minimum),static_cast<long long>(maximum));
}
