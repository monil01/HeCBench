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
  // Genuine Bellman-optimal traceback from the actual final cell.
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
  // Every emitted score must follow the independently maximized edit graph.
  FILE *f=fopen(argv[2],"r"); oracleRequire(f!=nullptr,"trace open");
  char header[64]; oracleRequire(fgets(header,sizeof(header),f) &&
      strcmp(header,"print traceback value:\n")==0,"source trace header");
  auto nextValue=[&](int expected) {
    int value; oracleRequire(fscanf(f,"%d",&value)==1 && value==expected,"every optimal emitted trace score");
  };
  i=n; j=n; nextValue(d[static_cast<size_t>(i)*s+j]);
  uint64_t traceSteps=0; int64_t traceScore=0;
  while(i || j) {
    oracleRequire(i>=0 && j>=0 && traceSteps<static_cast<uint64_t>(2*n),"trace bounds/progress");
    size_t k=static_cast<size_t>(i)*s+j;
    const int64_t invalid=std::numeric_limits<int64_t>::min()/2;
    int64_t candidates[3]={i&&j?static_cast<int64_t>(d[k-s-1])+ref[k]:invalid,
                           j?static_cast<int64_t>(d[k-1])-penalty:invalid,
                           i?static_cast<int64_t>(d[k-s])-penalty:invalid};
    int choice=0;
    for(int q=1;q<3;++q) if(candidates[q]>candidates[choice]) choice=q;
    oracleRequire(candidates[choice]==d[k],"emitted path follows Bellman optimum");
    traceScore+=choice==0?ref[k]:-penalty;
    if(choice==0){--i;--j;}else if(choice==1)--j;else --i;
    nextValue(d[static_cast<size_t>(i)*s+j]); ++traceSteps;
  }
  int extra; oracleRequire(fscanf(f,"%d",&extra)==EOF && fclose(f)==0,"source trace no extra scores");
  oracleRequire(traceScore==d[count-1],"emitted complete path conserves optimal score");
  printf("{\"status\":\"PASS\",\"dimension\":%d,\"penalty\":%d,\"timed_repeats\":%d,\"warmups\":100,"
         "\"full_cells_checked\":%zu,\"full_scores_checked\":%llu,\"RNG_draws_checked\":%d,"
         "\"optimal_score\":%d,\"optimal_path_steps\":%llu,\"emitted_trace_steps\":%llu,"
         "\"emitted_non_Bellman_steps\":%llu,\"min_interior_score\":%lld,\"max_interior_score\":%lld}\n",
         n,penalty,repeats,count,static_cast<unsigned long long>(n)*n,2*n,d[count-1],
         static_cast<unsigned long long>(optimalSteps),static_cast<unsigned long long>(traceSteps),
         0ULL,static_cast<long long>(minimum),static_cast<long long>(maximum));
}
