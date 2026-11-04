#define main nw_unused_driver
#include "../nw.cpp"
#undef main
#include "independent.h"
#include "oracle_table.h"
#include <sstream>
#include <string>

static unsigned long long pointChecks=0,phaseArrays=0;
static void fixture(int n,int penalty,unsigned seed,bool binary=false) {
  const int s=n+1,w=n/BLOCK_SIZE;
  std::vector<int> scores(static_cast<size_t>(s)*s,0),initial(scores.size(),0);
  OracleRng rng(seed);
  for(int i=1;i<=n;++i) initial[static_cast<size_t>(i)*s]=initial[i]=-i*penalty;
  for(int i=1;i<=n;++i) for(int j=1;j<=n;++j) {
    scores[static_cast<size_t>(i)*s+j]=binary ? (((seed>>(i%5))^(seed>>(5+j%5)))&1 ? -1:2)
                                                   : static_cast<int>(rng.next()%29)-14;
  }
  auto expected=oracleDP(scores,n,penalty);
  auto source=initial;
  nw_host(source.data(),scores.data(),s,penalty); // literal original CPU helper
  for(size_t k=0;k<source.size();++k) {
    oracleRequire(source[k]==expected[k],"original CPU helper vs independent longest path"); ++pointChecks;
  }
  auto actual=initial;
  for(int pass=0;pass<3;++pass) {
    int diag=0;
    for(int stage=0;stage<2*w-1;++stage) {
      if(stage<w) nw_upper(actual.data(),scores.data(),s,stage+1,penalty);
      else nw_lower(actual.data(),scores.data(),s,2*w-stage-1,penalty);
      diag=stage;
      for(int i=0;i<=n;++i) for(int j=0;j<=n;++j) {
        size_t k=static_cast<size_t>(i)*s+j;
        bool computed=pass || !i || !j || ((i-1)/BLOCK_SIZE+(j-1)/BLOCK_SIZE<=diag);
        oracleRequire(actual[k]==(computed?expected[k]:initial[k]),"every wavefront array point"); ++pointChecks;
      }
      ++phaseArrays;
    }
  }
  if(binary) for(int i=0;i<=4;++i) for(int j=0;j<=4;++j) {
    oracleRequire(actual[static_cast<size_t>(i)*s+j]==allPaths(scores,s,i,j,penalty),"all tiny monotone paths"); ++pointChecks;
  }
}

int main() {
  // All scoring entries are source-data provenance; known BLOSUM facts checked
  // separately from model data, without changing the numerical benchmark model.
  oracleRequire(memcmp(blosum62,oracle_blosum,sizeof(blosum62))==0,"all 576 source substitution entries");
  oracleRequire(blosum62[0][0]==4 && blosum62[4][4]==9 && blosum62[17][17]==11 &&
                blosum62[23][23]==1 && blosum62[23][0]==-4,"known source substitution fixtures");
  for(int i=0;i<24;++i) for(int j=0;j<24;++j)
    oracleRequire(blosum62[i][j]==blosum62[j][i],"substitution symmetry");
  srand(7); OracleRng rng(7);
  for(int k=0;k<32768;++k) oracleRequire(rng.next()==static_cast<unsigned>(rand()),"all standard raw RNG draws");
  // Bijective local anti-diagonals and dependency publication proof.
  std::vector<int> coverage(BLOCK_SIZE*BLOCK_SIZE,0),published((BLOCK_SIZE+1)*(BLOCK_SIZE+1),0);
  for(int k=0;k<=BLOCK_SIZE;++k) published[k]=published[k*(BLOCK_SIZE+1)]=1;
  auto visit=[&](int y,int x) {
    int s=BLOCK_SIZE+1;
    oracleRequire(x>0 && y>0 && x<=BLOCK_SIZE && y<=BLOCK_SIZE,"lane bounds");
    oracleRequire(published[(y-1)*s+x-1] && published[y*s+x-1] && published[(y-1)*s+x],"barrier dependencies published");
    ++coverage[(y-1)*BLOCK_SIZE+x-1]; published[y*s+x]=1;
  };
  for(int m=0;m<BLOCK_SIZE;++m) for(int tx=0;tx<=m;++tx) visit(m-tx+1,tx+1);
  for(int m=BLOCK_SIZE-2;m>=0;--m) for(int tx=0;tx<=m;++tx) visit(BLOCK_SIZE-tx,tx+BLOCK_SIZE-m);
  for(int value:coverage) oracleRequire(value==1,"each lane coordinate updated once");
  for(int blocks : {1,2,3,5,7}) for(int penalty : {1,2,10,999})
    fixture(blocks*BLOCK_SIZE,penalty,blocks*100+penalty);
  // All binary sequences up to length4 embed as prefixes in the source tile.
  // 31 choices each side, all prefix costs checked by exhaustive path enumeration.
  for(unsigned a=0;a<31;++a) for(unsigned b=0;b<31;++b)
    fixture(std::max(16,BLOCK_SIZE),2,a|(b<<5),true);
  // Direct trace guards: null stream, invalid dimension, invalid sentinel step.
  std::vector<int> bad(17*17,-5000),ref(bad.size(),0);
  oracleRequire(nw_trace(nullptr,bad.data(),ref.data(),17,10)==1,"trace null IO guard");
  for(int i=0;i<=15;++i) bad[i*17+15]=1000;
  FILE *invalid=tmpfile(); oracleRequire(invalid!=nullptr,"invalid trace tmpfile");
  oracleRequire(nw_trace(invalid,bad.data(),ref.data(),17,10)==1,"source sentinel OOB guard");
  fclose(invalid);
  FILE *f=tmpfile(); oracleRequire(f!=nullptr,"tmpfile");
  oracleRequire(nw_trace(f,bad.data(),ref.data(),1,10)==1,"trace dimension guard");
  // A valid diagonal-only fixture includes the final n,n score through origin.
  std::vector<int> equal(17*17),sub(equal.size(),4);
  for(int i=0;i<17;++i) for(int j=0;j<17;++j) equal[i*17+j]=4*std::min(i,j)-10*std::abs(i-j);
  oracleRequire(nw_trace(f,equal.data(),sub.data(),17,10)==0,"known diagonal source trace");
  rewind(f); char header[64]; oracleRequire(fgets(header,sizeof(header),f)!=nullptr,"trace header");
  for(int k=16;k>=0;--k) { int value; oracleRequire(fscanf(f,"%d",&value)==1 && value==4*k,"complete optimal trace sequence"); }
  fclose(f);
  printf("Independent/source accuracy PASS phase_arrays=%llu point_checks=%llu RNG_draws=32768 exhaustive_binary_pairs=961\n",phaseArrays,pointChecks);
}
