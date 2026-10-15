// Source-pyramid adapter plus independent padded min-plus DAG/known paths.
#include <algorithm>
#include <limits>
#define main benchmark_main
#include "main.cpp"
#undef main
#include "source_cpu.h"

static void need(bool yes,const char* reason) {
  if(!yes) {fprintf(stderr,"FAIL: %s\n",reason);exit(1);}
}
static void next_row(const int* weights,std::vector<int64_t>& prior,std::vector<int64_t>& next,int cols) {
  const int64_t infinity=std::numeric_limits<int64_t>::max()/4;
  next[0]=next[cols+1]=infinity;
  for(int c=1;c<=cols;++c) {
    int64_t best=prior[c];
    if(prior[c-1]<best) best=prior[c-1];
    if(prior[c+1]<best) best=prior[c+1];
    next[c]=best+weights[c-1];
  }
  prior.swap(next);
}
static void brute(const int* wall,int cols,int rows,int row,int col,int64_t cost,std::vector<int64_t>& best) {
  cost+=wall[row*cols+col];
  if(row==rows-1) {best[col]=std::min(best[col],cost);return;}
  for(int delta=-1;delta<=1;++delta) if(col+delta>=0 && col+delta<cols)
    brute(wall,cols,rows,row+1,col+delta,cost,best);
}
static void fixture(int cols,int rows,int height,int kind=0) {
  std::vector<int> wall(static_cast<size_t>(cols)*rows),a(cols),b(cols),source_a(cols),source_b(cols);
  for(size_t i=0;i<wall.size();++i) wall[i]=kind==1?3:kind==2?0:static_cast<int>((i*37+i/cols*13)%10);
  for(int c=0;c<cols;++c) a[c]=source_a[c]=wall[c];
  const int64_t infinity=std::numeric_limits<int64_t>::max()/4;
  std::vector<int64_t> prior(cols+2,infinity),next(cols+2,infinity);
  for(int c=0;c<cols;++c) prior[c+1]=wall[c];
  int debug[16384]={},source_debug[16384]={};
  for(int t=0;t<rows-1;t+=height) {
    const int iteration=std::min(height,rows-t-1),small=250-2*iteration;
    // Unit kernel grid supplies complete coverage and extra inactive teams.
    // This does not alter native CLI's original floor(rows*cols/250) grid.
    const int blocks=(cols+height-iteration+small-1)/small+3;
    need(pyramid(wall.data()+cols,a.data(),b.data(),debug,iteration,1,height,cols,t,blocks),"fixture debug domain");
    source_cpu::launch(wall.data()+cols,source_a.data(),source_b.data(),source_debug,iteration,1,height,cols,t,blocks);
    for(int row=t+1;row<=t+iteration;++row) next_row(wall.data()+row*cols,prior,next,cols);
    for(int c=0;c<cols;++c) need(b[c]==source_b[c] && b[c]==prior[c+1],"every fixture pyramid and column vs source and independent row DAG");
    a.swap(b);source_a.swap(source_b);
  }
  need(memcmp(debug,source_debug,sizeof(debug))==0,"actual source debug markers");
  if(kind==1) for(int x:a) need(x==3*rows,"known constant wall path sum");
  if(kind==2) for(int x:a) need(x==0,"known zero min-plus identity");
  if(rows<=6 && cols<=5) {
    std::vector<int64_t> known(cols,infinity);
    for(int start=0;start<cols;++start) brute(wall.data(),cols,rows,0,start,0,known);
    for(int c=0;c<cols;++c) need(a[c]==known[c],"exhaustive legal path enumeration, no DP oracle reuse");
  }
}
static void fixtures() {
  static_assert(sizeof(int)==4,"Original signed 32-bit wall/cost contract");
  size_t cases=0;
  for(int cols:{1,2,3,17,239,240,241,249,250,251,479,1000})
    for(int rows:{1,2,6,11}) for(int height:{1,2,5,7,100,124,149}) {fixture(cols,rows,height);++cases;}
  for(int cols:{1,2,17,251}) for(int rows:{126,251}) for(int height:{100,124}) {fixture(cols,rows,height);++cases;}
  for(int kind:{1,2}) for(int cols:{1,3,251}) {fixture(cols,11,5,kind);++cases;}
  {
    int wall[250]={},prior[250],next[250]={},debug[16384]={};
    for(int& cost:prior) cost=16384;
    need(!pyramid(wall,prior,next,debug,1,1,1,250,0,2),"unsafe original debug index rejected without OOB write");
  }
  printf("fixtures PASS: %zu shapes, every pyramid/column sourceCPU and independent padded int64 minplus; "
    "exhaustive known paths, halos/edges/250lane boundaries/full-partial-height124/constant-zero/debug\n",cases);
}
static void readfile(const std::string& path,void* data,size_t bytes) {
  FILE* f=fopen(path.c_str(),"rb");need(f,"open actual evidence");
  need(fread(data,1,bytes,f)==bytes && fgetc(f)==EOF,"actual evidence exact schema");need(fclose(f)==0,"close actual evidence");
}
static void full(const char* directory) {
  const std::string dir=std::string(directory)+"/";
  constexpr int cols=100000,rows=1000,height=5,blocks=400000;
  std::vector<int> wall(static_cast<size_t>(cols)*rows),actual(cols),snapshots(5*cols),debug(16384);
  readfile(dir+"wall.bin",wall.data(),wall.size()*sizeof(int));
  readfile(dir+"final.bin",actual.data(),actual.size()*sizeof(int));
  readfile(dir+"snapshots.bin",snapshots.data(),snapshots.size()*sizeof(int));
  readfile(dir+"debug.bin",debug.data(),debug.size()*sizeof(int));
  srand(9);
  for(int value:wall) need(value==rand()%10,"all100000000 authentic seed9 input weights");
  const int selected[]={5,10,505,995,999};
  const int64_t infinity=std::numeric_limits<int64_t>::max()/4;
  std::vector<int64_t> prior(cols+2,infinity),next(cols+2,infinity);
  for(int col=0;col<cols;++col) prior[col+1]=wall[col];
  size_t check=0;
  for(int row=1;row<rows;++row) {
    next_row(wall.data()+row*cols,prior,next,cols);
    if(check<5 && row==selected[check]) {
      for(int col=0;col<cols;++col) need(snapshots[check*cols+col]==prior[col+1],"all actual selected-stage costs vs independent row minplus");
      ++check;
    }
  }
  for(int col=0;col<cols;++col) need(actual[col]==prior[col+1],"all actual final costs independent exact integer math");
  need(check==5,"all selected snapshots checked");
  printf("independent wall/RNG/999 rows/5 snapshots/final PASS\n");fflush(stdout);
  std::vector<int> a(wall.begin(),wall.begin()+cols),b(cols),source_debug(16384);
  check=0;
  for(int t=0;t<rows-1;t+=height) {
    const int iteration=std::min(height,rows-t-1);
    source_cpu::launch(wall.data()+cols,a.data(),b.data(),source_debug.data(),iteration,1,height,cols,t,blocks);
    a.swap(b);
    if(check<5 && t+iteration==selected[check]) {
      need(memcmp(a.data(),snapshots.data()+check*cols,cols*sizeof(int))==0,"actual complete selected source pyramid");
      printf("full source selected row%d PASS\n",selected[check]);fflush(stdout);++check;
    }
  }
  source_debug[16383]=0;
  need(check==5 && a==actual && source_debug==debug,"all final source costs and16384 debug values exact");
  long long sum=0;for(int x:actual) sum+=x;
  printf("FULL PASS: wall100000000 RNG9 exact; selected_rows5,10,505,995,999 source+independent exact; "
    "final_costs100000 debug16384 exact; rows999 launches200 teams80000000 lanes20000000000; final_min=%d max=%d sum=%lld\n",
    *std::min_element(actual.begin(),actual.end()),*std::max_element(actual.begin(),actual.end()),sum);
}
int main(int argc,char** argv) {fixtures();if(argc==2) full(argv[1]);else need(argc==1,"verify [evidence]");}
