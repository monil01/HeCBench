// Test-only mathematical/graph oracle. Never linked into production main.
#include <vector>
#include <array>
#include <algorithm>
#include <cstdint>
#define main benchmark_main
#include "main.cpp"
#undef main
namespace untouched {
#include "../bn-cuda/reference.h"
int C(int n,int a) { return ::C(n,a); }
}

static void need(bool condition,const char* message) {
  if(!condition) { fprintf(stderr,"FAIL: %s\n",message); exit(1); }
}
struct Combination { int count; int p[4]; };
static std::vector<Combination> combinations;
static void enumerate(Combination c,int next,int n,int wanted) {
  if(c.count==wanted) { combinations.push_back(c); return; }
  for(int p=next;p<=n-(wanted-c.count)+1;++p) {
    c.p[c.count]=p;
    ++c.count; enumerate(c,p+1,n,wanted); --c.count;
  }
}
static void all_combinations(int n) {
  combinations.clear();
  for(int k=0;k<=4;++k) enumerate(Combination{0,{}},1,n,k);
}
static void mapped(const Combination& c,int node,int* actual) {
  for(int i=0;i<c.count;++i) actual[i]=c.p[i]<=node ? c.p[i]-1 : c.p[i];
}
static float discrete_score(const int* observations,const float* table,int node,
                            const Combination& c,double* truth=nullptr) {
  int count[16][2]={}, actual[4];
  mapped(c,node,actual);
  // Independent one-pass joint contingency table, not source's repeated scan
  // per parent state, D_getState, D_findComb or D_findindex.
  for(int row=0;row<DATA_N;++row) {
    int state=0,place=1;
    for(int p=0;p<c.count;++p) {
      state+=place*observations[row*NODE_N+actual[p]]; place*=2;
    }
    ++count[state][observations[row*NODE_N+node]];
  }
  static double factorial[DATA_N+2];
  static bool ready=false;
  if(!ready) {
    for(int n=0;n<DATA_N+2;++n) factorial[n]=lgamma(static_cast<double>(n)+1);
    ready=true;
  }
  float result=0;
  double mathematical=0;
  for(int state=0;state<(1<<c.count);++state) {
    const int a=count[state][0],b=count[state][1];
    float term=0;
    term+=table[a]; term+=table[b]; term-=table[a+b+1]; term+=table[1];
    result+=term;
    mathematical+=factorial[a]+factorial[b]-factorial[a+b+1];
  }
  if(truth) *truth=mathematical;
  return result;
}
static void fixtures() {
  all_combinations(NODE_N-1);
  need(combinations.size()==149986,"original complete combination count");
  for(size_t id=0;id<combinations.size();++id) {
    int p[5]={}, h[5]={},arr[5]={};
    D_findComb(p,static_cast<int>(id),44); H_findComb(h,static_cast<int>(id),44);
    const auto& c=combinations[id];
    for(int i=0;i<4;++i) need(p[i]==(i<c.count?c.p[i]:-1) && h[i]==p[i],
      "all source combination enumerations versus independent lexicographic lists");
    for(int i=0;i<c.count;++i) arr[i+1]=c.p[i];
    need(D_findindex(arr,c.count)==static_cast<int>(id) && H_findindex(arr,c.count)==static_cast<int>(id),
      "all combination rank roundtrips");
  }
  for(int k=0;k<=4;++k) {
    int state[5]={};
    for(int t=0;t<(1<<k);++t) {
      need(D_getState(k,state,t),"state enumeration reachability");
      for(int p=0;p<k;++p) need(state[p]==(t/(1<<p))%2,"base2 parent states");
    }
    need(!D_getState(k,state,1<<k),"state enumeration terminal bound");
  }
  for(int selected=0;selected<256;++selected) {
    float shared[256]; int winners[256];
    for(int lane=0;lane<256;++lane) {shared[lane]=-500.f; winners[lane]=lane;}
    shared[selected]=-1.f;
    float result=0;
    need(reduceBlock(shared,winners,result)==selected && result==-1.f,"all 256 winner bit paths");
  }
  for(int a=0;a<256;++a) for(int b=a;b<256;++b) {
    float shared[256]; int winners[256];
    for(int lane=0;lane<256;++lane) {shared[lane]=-500.f; winners[lane]=lane;}
    shared[a]=shared[b]=-1.f;
    float result=0;
    need(reduceBlock(shared,winners,result)==a && result==-1.f,"every pairwise first-task tie");
  }
  Pre_logGamma();
  double maxLG=0;
  for(int n=0;n<DATA_N+2;++n) maxLG=std::max(maxLG,fabs(static_cast<double>(LG[n])-lgamma(n+1.0)));
  need(LG[0]==0 && maxLG<1e-3,"log-factorial table mathematical accuracy at source tolerance");
  const int prefix=64;
  std::vector<float> kernel(prefix*NODE_N),ref(prefix*NODE_N),original(prefix*NODE_N);
  genScoreKernel(prefix,kernel.data(),data,LG);
  genScore_ref(prefix,ref.data(),data,LG);
  untouched::genScore_ref(prefix,original.data(),data,LG);
  double maxtruth=0;
  for(int node=0;node<NODE_N;++node) for(int id=0;id<prefix;++id) {
    double truth=0;
    const float expected=discrete_score(data,LG,node,combinations[id],&truth);
    need(kernel[node*prefix+id]==expected && ref[node*prefix+id]==expected &&
         original[node*prefix+id]==expected,
      "source CPU and production versus independent contingency/FP32 mathematics");
    maxtruth=std::max(maxtruth,fabs(expected-truth));
  }
  // Analytic data: balanced independent child and four binary parents.
  // DATA_N remains 600; exact contingency oracle validates Dirichlet(1,1)
  // marginal probability, including empty cells and four-parent states.
  int observations[DATA_N*NODE_N]={};
  for(int row=0;row<DATA_N;++row) for(int col=0;col<5;++col)
    observations[row*NODE_N+col]=(row/(1<<col))%2;
  for(int k=0;k<=4;++k) {
    Combination c{k,{1,2,3,4}};
    double truth;
    float value=discrete_score(observations,LG,4,c,&truth);
    need(isfinite(value) && value<0,"known discrete Bayes four-parent fixture");
    int synthetic_counts[16][2]={};
    for(int row=0;row<DATA_N;++row) {
      int group=row%(1<<k); ++synthetic_counts[group][(row/16)%2];
    }
    long double probability_log=0;
    for(int s=0;s<(1<<k);++s) {
      const int a=synthetic_counts[s][0],b=synthetic_counts[s][1];
      // Product of beta-binomial factors, not lgamma or source table.
      for(int n=1;n<=a;++n) probability_log+=logl(n);
      for(int n=1;n<=b;++n) probability_log+=logl(n);
      for(int n=1;n<=a+b+1;++n) probability_log-=logl(n);
    }
    need(fabsl(probability_log-truth)<1e-9L,"Bayesian marginal product identity");
  }
  // Full 45-node synthetic score surface; exercise >256 tasks, final partial
  // and entirely inactive blocks, every parent payload and source CPU ties.
  sizepernode=149986;
  std::vector<float> local(static_cast<size_t>(NODE_N)*sizepernode,-1000.f);
  std::vector<float> block(sizepernode/256+1);
  std::vector<int> payload((sizepernode/256+1)*4);
  for(size_t i=0;i<local.size();++i) local[i]=-static_cast<float>(1+(i*37)%997);
  for(int node=0;node<NODE_N;++node) {
    bool mask[NODE_N]={};
    for(int p=0;p<NODE_N;++p) mask[p]=p!=node && p%3!=node%3;
    int available=0; for(bool bit:mask) available+=bit;
    const int total=1+available+C(available,2)+C(available,3)+C(available,4);
    const int blocks=total/256+1;
    computeKernel(1,sizepernode,local.data(),mask,node,total,block.data(),payload.data(),blocks);
    for(int bid=0;bid<blocks;++bid) {
      // Source CPU over this task range: shifted mask combination domain uses
      // untouched helper mapping, independent from production reduction tree.
      float best=-999999999999999.f; int bestp[4]={};
      int pre[NODE_N]={},n=1; for(int p=0;p<NODE_N;++p) if(mask[p]) pre[n++]=p;
      for(int task=bid*256;task<std::min(total,(bid+1)*256);++task) {
        int p[5]={}; H_findComb(p,task,available); int count=0;
        for(;count<4 && p[count]>=0;++count) p[count]=pre[p[count]]+(pre[p[count]]<=node);
        for(int j=count;j>0;--j) p[j]=p[j-1];
        p[0]=0;
        const float v=local[node*sizepernode+H_findindex(p,count)];
        if(v>best) {best=v; for(int j=0;j<4;++j) bestp[j]=p[j+1];}
      }
      need(block[bid]==best && memcmp(payload.data()+bid*4,bestp,sizeof(bestp))==0,
        "all actual per-team scores and parent payloads versus source CPU");
    }
    for(int p=0;p<NODE_N;++p) orders[node][p]=p<node;
  }
  scores=block.data(); parents=payload.data();
  bool parentmask[NODE_N];
  float actual=findBestGraph(local.data(),payload.data(),block.data(),parentmask);
  bool saved[NODE_N][NODE_N]; memcpy(saved,graph,sizeof(saved));
  need(graph_valid(),"known total-order graph DAG and adjacent-parent decode");
  float reference=findBestGraph_ref(local.data());
  need(actual==reference && memcmp(saved,graph,sizeof(saved))==0,"full graph source CPU comparison");
  // Original order/acceptance helpers and graph payload sorting, without a
  // substituted short main or reduced production standard.
  srand(2); initial();
  need(sizepernode==149986,"original initialization dimensions");
  int ranks[NODE_N]; for(int n=0;n<NODE_N;++n) ranks[n]=n;
  srand(2); int swaps=rand()%10000;
  for(int j=0;j<swaps;++j) {int a=rand()%NODE_N,b=rand()%NODE_N; std::swap(ranks[a],ranks[b]);}
  for(int n=0;n<NODE_N;++n) for(int p=0;p<NODE_N;++p)
    need(orders[n][p]==(ranks[n]>ranks[p]),"source initialization versus independent permutation");
  srand(19); int a=rand()%NODE_N,b=rand()%NODE_N; std::swap(ranks[a],ranks[b]);
  srand(19); genOrders();
  for(int n=0;n<NODE_N;++n) for(int p=0;p<NODE_N;++p)
    need(orders[n][p]==(ranks[n]>ranks[p]),"source joint row-column swap");
  preScore=-5000; score=-200; srand(13);
  need(ConCore()==1 && preScore==score && memcmp(preOrders,orders,sizeof(orders))==0,
    "known improving Metropolis acceptance");
  score=-1e9f; srand(13);
  need(ConCore()==0 && preScore==-200,"known vanishing-likelihood rejection");
  for(int slot=0;slot<HIGHEST;++slot) {
    memset(bestGraph[slot],0,sizeof(bestGraph[slot])); bestGraph[slot][slot+1][0]=true;
  }
  maxScore[0]=-300; maxScore[1]=-100; maxScore[2]=-200; sortGraph();
  need(maxScore[0]==-100 && maxScore[1]==-200 && maxScore[2]==-300 &&
    bestGraph[0][2][0] && bestGraph[1][3][0] && bestGraph[2][1][0],"source top3 score/graph payload sorting");
  free(localscore); free(localscore_ref); localscore=localscore_ref=nullptr;
  free(LG); LG=nullptr;
  printf("fixtures PASS: 149986 combination ranks; all 256 lane winners; all 32896 tie pairs; "
         "source/mathematical 2880 scores; 45-node team parent/graph fixtures; maxLG=%g maxFP32truth=%g\n",maxLG,maxtruth);
}

static void readfile(const std::string& path,void* target,size_t bytes) {
  FILE* fp=fopen(path.c_str(),"rb"); need(fp!=nullptr,"open evidence");
  need(fread(target,1,bytes,fp)==bytes && fgetc(fp)==EOF,"exact saved schema/length");
  need(fclose(fp)==0,"close evidence");
}
static void full(const char* directory) {
  const std::string dir=std::string(directory)+"/";
  int observations[DATA_N*NODE_N]; float table[DATA_N+2];
  readfile(dir+"data.bin",observations,sizeof(observations));
  readfile(dir+"LG.bin",table,sizeof(table));
  need(table[0]==0,"actual log0 factorial initialized");
  for(int n=0;n<DATA_N+2;++n)
    need(isfinite(table[n]) && fabs(table[n]-lgamma(n+1.0))<1e-3,"actual full log-factorial mathematics");
  need(memcmp(observations,data,sizeof(data))==0,"authentic embedded observations");
  for(int x:observations) need(x==0||x==1,"binary observations");
  std::vector<float> local(6749370),source(6749370);
  readfile(dir+"localscore.bin",local.data(),local.size()*sizeof(float));
  readfile(dir+"source-localscore.bin",source.data(),source.size()*sizeof(float));
  need(memcmp(local.data(),source.data(),local.size()*sizeof(float))==0,"all source CPU scores bit exact");
  all_combinations(44);
  double maxtruth=0; size_t over_source_tolerance=0;
  for(int node=0;node<NODE_N;++node) {
    for(int id=0;id<149986;++id) {
      double truth=0;
      const float expected=discrete_score(observations,table,node,combinations[id],&truth);
      const float actual=local[node*149986+id];
      need(isfinite(actual) && actual==expected,"full independent local-score mathematics");
      double delta=fabs(actual-truth); maxtruth=std::max(maxtruth,delta);
      over_source_tolerance+=delta>1e-3;
    }
    printf("independent full local node %d/45 PASS\n",node+1); fflush(stdout);
  }
  FILE* fp=fopen((dir+"search.bin").c_str(),"rb"); need(fp,"search trace");
  int rank[NODE_N],accepted_rank[NODE_N]; for(int n=0;n<NODE_N;++n) rank[n]=n;
  srand(2); const int swaps=rand()%10000;
  for(int j=0;j<swaps;++j) {int a=rand()%NODE_N,b=rand()%NODE_N; std::swap(rank[a],rank[b]);}
  memcpy(accepted_rank,rank,sizeof(rank));
  bool initial_order[NODE_N][NODE_N];
  readfile(dir+"initial-orders.bin",initial_order,sizeof(initial_order));
  for(int n=0;n<NODE_N;++n) for(int p=0;p<NODE_N;++p)
    need(initial_order[n][p]==(rank[n]>rank[p]),"independent source seed2 initial permutation");
  struct Accepted { float score; bool edges[NODE_N][NODE_N]; };
  std::vector<Accepted> unique;
  float previous=-99999999999.f;
  bool previous_graph[NODE_N][NODE_N]={};
  for(int iteration=0;iteration<100;++iteration) {
    bool order[NODE_N][NODE_N],edges[NODE_N][NODE_N]; float pernode[NODE_N],total;
    need(fread(order,sizeof(order),1,fp)==1 && fread(pernode,sizeof(pernode),1,fp)==1 &&
      fread(edges,sizeof(edges),1,fp)==1 && fread(&total,sizeof(total),1,fp)==1,"all 100 search records");
    memcpy(rank,accepted_rank,sizeof(rank)); const int moves=rand()%6;
    for(int j=0;j<moves;++j) {int a=rand()%NODE_N,b=rand()%NODE_N; std::swap(rank[a],rank[b]);}
    float sum=0; bool expected[NODE_N][NODE_N]={};
    for(int node=0;node<NODE_N;++node) {
      for(int p=0;p<NODE_N;++p) need(order[node][p]==(rank[node]>rank[p]),"all source order RNG draws");
      float best=-999999999999999.f; int bestid=-1;
      for(int id=0;id<149986;++id) {
        int actual[4]; mapped(combinations[id],node,actual); bool allowed=true;
        for(int p=0;p<combinations[id].count;++p) if(!order[node][actual[p]]) allowed=false;
        if(allowed && local[node*149986+id]>best) {best=local[node*149986+id]; bestid=id;}
      }
      need(bestid>=0 && pernode[node]==best,"every actual per-node best score");
      int actual[4]; mapped(combinations[bestid],node,actual);
      for(int p=0;p<combinations[bestid].count;++p) expected[node][actual[p]]=true;
      sum+=best;
    }
    need(sum==total && memcmp(expected,edges,sizeof(edges))==0,"all actual per-node parents and final search graphs");
    memcpy(graph,edges,sizeof(edges)); memcpy(orders,order,sizeof(order));
    need(graph_valid(),"every actual candidate graph acyclic and order-consistent");
    const float draw=log((rand()%100000)/100000.0);
    if(draw<total-previous) {previous=total; memcpy(accepted_rank,rank,sizeof(rank)); memcpy(previous_graph,edges,sizeof(edges));}
    bool duplicate=false; for(const auto& record:unique) if(record.score==previous) duplicate=true;
    if(!duplicate) {Accepted record; record.score=previous; memcpy(record.edges,previous_graph,sizeof(record.edges)); unique.push_back(record);}
  }
  need(fgetc(fp)==EOF && fclose(fp)==0,"search exact length");
  float best_scores[HIGHEST]; bool best_graphs[HIGHEST][NODE_N][NODE_N];
  readfile(dir+"best-scores.bin",best_scores,sizeof(best_scores));
  readfile(dir+"best-graphs.bin",best_graphs,sizeof(best_graphs));
  need(unique.size()>=HIGHEST,"three unique accepted scores");
  for(int slot=0;slot<HIGHEST;++slot) {
    int winner=-1;
    for(size_t j=0;j<unique.size();++j) if(winner<0 || unique[j].score>unique[winner].score) winner=static_cast<int>(j);
    need(best_scores[slot]==unique[winner].score && memcmp(best_graphs[slot],unique[winner].edges,sizeof(unique[winner].edges))==0,
      "independent top3 distinct accepted graph selection");
    unique.erase(unique.begin()+winner);
  }
  printf("FULL PASS: 6749370 source-bitexact and independent FP32 local scores; 4500 node scores/parent sets; "
    "100 complete RNG/search/acceptance/DAG iterations; top3 final graphs; double-lgamma max_abs=%g count_abs_gt_1e-3=%zu\n",
    maxtruth,over_source_tolerance);
}
int main(int argc,char** argv) {
  fixtures();
  if(argc==2) full(argv[1]); else need(argc==1,"verify [standard evidence directory]");
}
