#define STREAMCLUSTER_AUDIT
#define main streamcluster_native_main
#include "streamcluster.cpp"
#undef main
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
static size_t checks=0;static long double max_error=0;
static void must(bool yes,const char *name){++checks;if(!yes){fprintf(stderr,"FAIL %s at check%zu\n",name,checks);exit(1);}}
static void close_value(long double actual,long double expected,const char *name){long double e=fabsl(actual-expected)/std::max(1.L,fabsl(expected));max_error=std::max(max_error,e);must(std::isfinite(actual)&&std::isfinite(expected)&&e<=1.e-3L,name);}
void streamclusterKernelAudit(const float *coords,const Point_Struct*points,const int*table,const char*membership,const float*work,int n,int d,int K,long x){
  for(int i=0;i<n;++i){
    float value=0;long double ideal=0;
    for(int j=0;j<d;++j){float delta=coords[j*n+i]-coords[j*n+x];value+=delta*delta;
      long double diff=(long double)coords[j*n+i]-coords[j*n+x];ideal+=diff*diff;}
    value*=points[i].weight;ideal*=points[i].weight;close_value(value,ideal,"independent weighted Euclidean distance");
    bool change=value<points[i].cost;must(membership[i]==(change?'1':0),"strict source membership all logical points");
    for(int col=0;col<K+1;++col){float expected=0;if(change&&col==K)expected=value-points[i].cost;
      if(!change&&col==table[points[i].assign])expected=points[i].cost-value;
      must(work[i*(K+1)+col]==expected,"all pgain scatter cells/source FP32 order");}
  }
}
static void release_cache(){free(coord_h);free(gl_lower);free(work_mem_h);free(p_h);coord_h=nullptr;gl_lower=nullptr;work_mem_h=nullptr;p_h=nullptr;c=0;}
static void fixture(int n,int d,int centers,long candidate,float z){
  std::vector<float> coords(size_t(n)*d);std::vector<Point> p(n);
  for(int i=0;i<n;++i){p[i].coord=coords.data()+size_t(i)*d;p[i].weight=1+float(i%3)*.5f;
    for(int j=0;j<d;++j)p[i].coord[j]=float((i*17+j*13)%31)/8.f;
    p[i].assign=i%centers;p[i].cost=0;}
  for(int i=0;i<n;++i)p[i].cost=dist(p[i],p[p[i].assign],d)*p[i].weight;
  std::vector<long> oldassign(n);std::vector<float> oldcost(n),newcost(n);std::vector<long double> low(centers,z);
  std::vector<int> table(n,-71);std::vector<char> membership(n,7);bool*is=new bool[n]();
  for(int j=0;j<centers;++j)is[j]=true;
  for(int i=0;i<n;++i){oldassign[i]=p[i].assign;oldcost[i]=p[i].cost;
    long double distance=0;for(int j=0;j<d;++j){long double delta=(long double)p[i].coord[j]-p[candidate].coord[j];distance+=delta*delta;}
    newcost[i]=float(distance*p[i].weight);
    if(newcost[i]>=oldcost[i])low[oldassign[i]]+=(long double)oldcost[i]-newcost[i];}
  long double delta=z;int closed=0;
  for(int i=0;i<n;++i)delta+=std::min(0.L,(long double)newcost[i]-oldcost[i]);
  for(auto value:low)if(value>0){delta-=value;++closed;}
  Points points={n,d,p.data()};long K=centers;long times[5]={};release_cache();
  float improvement=pgain(candidate,&points,z,&K,centers+4,is,table.data(),membership.data(),times,times+1,times+2,times+3,times+4);
  close_value(improvement,std::max(0.L,-delta),"independent facility closure/open objective");
  if(delta<-.001L){must(K==centers+1-closed,"center count exact independent closure count");
    for(int i=0;i<n;++i){long expected=(newcost[i]<oldcost[i]||low[oldassign[i]]>0)?candidate:oldassign[i];must(p[i].assign==expected,"all final point assignments");close_value(p[i].cost,expected==candidate?newcost[i]:oldcost[i],"updated source point cost");}}
  if(delta>.001L){must(K==centers,"rejected candidate unchanged count");for(int i=0;i<n;++i)must(p[i].assign==oldassign[i]&&p[i].cost==oldcost[i],"rejected candidate unchanged state");}
  delete[]is;release_cache();
}
int main(){
  nproc=1;uint64_t rng=(UINT64_C(1)<<16)+0x330e;srand48(1);
  for(int j=0;j<100000;++j){rng=(rng*UINT64_C(0x5deece66d)+11)&((UINT64_C(1)<<48)-1);must(lrand48()==long(rng>>17),"independent48bit source RNG");}
  for(int n:{1,2,3,31,255,256,257,513})for(int d:{1,3,7,256}){
    int K=std::min(n,4);for(float z:{.25f,4.f,100.f})fixture(n,d,K,n-1,z);}
  fixture(65536,256,4,371,20.f);
  // Analytic weighted-centroid fixture; no clustering optimizer used as oracle.
  float coords[6][3]={{0,0,0},{2,4,6},{10,0,0},{14,8,12},{20,1,2},{24,5,6}};Point p[6];
  for(int i=0;i<6;++i){p[i]={float(i%2+1),coords[i],i-i%2,0};}
  Points points={6,3,p};contcenters(&points);
  for(int i=0;i<6;i+=2){must(p[i].weight==3,"analytic centroid totalweight");for(int j=0;j<3;++j){
      const long double expected[3][3]={{4.L/3,8.L/3,4},{38.L/3,16.L/3,8},{68.L/3,11.L/3,14.L/3}};
      close_value(p[i].coord[j],expected[i/2][j],"independent weighted mean");}}
  printf("PASS %zu pgain/source-order/math/RNG/centroid checks maxscaled=%Lg\n",checks,max_error);
}
