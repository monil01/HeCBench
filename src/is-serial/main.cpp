// Serial translation of src/is-cuda: NAS Parallel Benchmarks4.1 IS.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../is-cuda/is.h"

static constexpr uint64_t mask=(uint64_t(1)<<46)-1;
static double random_step(uint64_t& state) {
  state=(state*1220703125ULL)&mask;
  return static_cast<double>(state)/70368744177664.;
}

// Independent source double-split modulo recurrence used only for checking.
static double source_step(double& x) {
  constexpr double r23=1./8388608.,t23=8388608.,r46=1./70368744177664.,t46=70368744177664.;
  const double a=1220703125.,a1=static_cast<int>(r23*a),a2=a-t23*a1;
  const double x1=static_cast<int>(r23*x),x2=x-t23*x1;
  const double t1=a1*x2+a2*x1,z=t1-t23*static_cast<int>(r23*t1),t3=t23*z+a2*x2;
  x=t3-t46*static_cast<int>(r46*t3);
  return r46*x;
}

static bool checks() {
  uint64_t state=314159265ULL;double double_state=314159265.;
  for(int i=0;i<10000;++i)if(random_step(state)!=source_step(double_state))return false;
  const std::vector<int> values={4,0,3,4,1,3,0};
  std::vector<int> rank(5),sorted(values.size()),expected=values;
  for(int x:values)++rank[x];
  for(size_t k=1;k<rank.size();++k)rank[k]+=rank[k-1];
  for(int x:values)sorted[--rank[x]]=x;
  std::sort(expected.begin(),expected.end());
  return sorted==expected;
}

static void indices(int*index,int*expected) {
  const int all_index[5][5]={{48427,17148,23627,62548,4431},{357773,934767,875723,898999,404505},{2112377,662041,5336171,3642833,4250760},{41869,812306,5102857,18232239,26860214},{44172927,72999161,74326391,129606274,21736814}};
  const int all_rank[5][5]={{0,18,346,64917,65463},{1249,11698,1039987,1043896,1048018},{104,17523,123928,8288932,8388264},{33422937,10244,59149,33135281,99},{61147,882988,266290,133997595,133525895}};
  const int which=CLASS=='S'?0:CLASS=='W'?1:CLASS=='A'?2:CLASS=='B'?3:4;
  for(int i=0;i<5;++i){index[i]=all_index[which][i];expected[i]=all_rank[which][i];}
}

static int adjusted(int i,int rank,int iteration) {
  if(CLASS=='W')return rank+(i<2 ? iteration-2 : -iteration);
  if(CLASS=='A')return rank+(i<=2 ? iteration-1 : -(iteration-1));
  if(CLASS=='B')return rank+((i==1||i==2||i==4)?iteration:-iteration);
  return rank+(i<=2 ? iteration : -iteration);
}

int main(int argc,char**argv) {
  if(argc==2&&std::strcmp(argv[1],"--check")==0){bool ok=checks();std::puts(ok?"Independent46-bit RNG and rank checks PASS":"FAIL");return ok?0:1;}
  std::printf("\n\n NAS Parallel Benchmarks 4.1 IS Benchmark\n\n Size:  %ld  (class %c)\n Iterations:   %d\n",static_cast<long>(TOTAL_KEYS),CLASS,MAX_ITERATIONS);
  if(argc!=4){std::printf("Usage: %s <threads per block for create> <threads per block for rank> <threads per block for verify>\n",argv[0]);return 1;}
  for(int i=1;i<4;++i){errno=0;char*end;long x=std::strtol(argv[i],&end,10);if(errno||end==argv[i]||*end||x<1||x>1024)return 1;}
  std::vector<int> keys(NUM_KEYS),counts(MAX_KEY);
  uint64_t state=314159265ULL;
  for(int&i:keys){double value=random_step(state);value+=random_step(state);value+=random_step(state);value+=random_step(state);i=static_cast<int>((MAX_KEY/4)*value);}
  int index[5],expected[5];indices(index,expected);
  int passed=0;
  const auto start=std::chrono::steady_clock::now();
  for(int iteration=1;iteration<=MAX_ITERATIONS;++iteration){
    keys[iteration]=iteration;keys[iteration+MAX_ITERATIONS]=MAX_KEY-iteration;
    std::fill(counts.begin(),counts.end(),0);
    for(int key:keys)++counts[key];
    for(int i=1;i<MAX_KEY;++i)counts[i]+=counts[i-1];
    for(int i=0;i<5;++i){const int key=keys[index[i]];if(key>0&&key<=NUM_KEYS-1&&counts[key-1]==adjusted(i,expected[i],iteration))++passed;}
  }
  const double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()/MAX_ITERATIONS;
  std::printf("Average execution time of the rank kernels %f (s)\n",seconds);
  std::vector<int> sorted(keys.size()),oracle=keys;
  for(int key:keys)sorted[--counts[key]]=key;
  std::sort(oracle.begin(),oracle.end());
  if(sorted==oracle)++passed;
  const bool ok=passed==5*MAX_ITERATIONS+1;
  std::puts(ok?"PASS":"FAIL");return ok?0:1;
}
