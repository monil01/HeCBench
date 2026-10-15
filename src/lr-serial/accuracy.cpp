// TEST ONLY: independent centered long-double OLS and recursively evaluated
// source reduction DAG. Never linked into the benchmark executable.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <algorithm>
#include "kernel.h"
#include "state_io.h"
extern int cpu_offset;
static unsigned long checks;
static long double worst;
static void exact(float a, float b, const char *label) {
  ++checks;
  if (memcmp(&a, &b, sizeof(float))) {
    fprintf(stderr,"FAIL exact %s got%.9g expected%.9g\n",label,a,b); exit(1);
  }
}
static void near(long double a, long double b, const char *label) {
  ++checks;
  long double error=fabsl(a-b)/std::max(1.L,fabsl(b));
  worst=std::max(worst,error);
  if (!isfinite(a) || !isfinite(b) || error>1e-3L) {
    fprintf(stderr,"FAIL math %s got%.18Lg expected%.18Lg normalized%.9Lg\n",label,a,b,error); exit(1);
  }
}
// Backward traversal of the source dependency DAG, independent of staged arrays.
// Widths are fixed by the original odd63-lane barrier sequence.
static float node(const float *leaves,int level,int lane) {
  const int widths[]={63,31,15,7,3,1};
  if (!level) return leaves[lane];
  int old=widths[level-1], half=old/2;
  float value=node(leaves,level-1,lane)+node(leaves,level-1,lane+half);
  if ((old&1) && lane==half-1) value+=node(leaves,level-1,old-1);
  return value;
}
static void file_exact(const char *prefix,const char *stage,const float *groups,
                       size_t n,size_t width,const float *total) {
  if (!prefix) return;
  char path[4096]; snprintf(path,sizeof(path),"%s.%s",prefix,stage);
  FILE *f=fopen(path,"rb"); if(!f){perror(path);exit(1);}
  for(size_t i=0;i<(n+1)*width;++i) {
    float value; if(fread(&value,sizeof(value),1,f)!=1){fprintf(stderr,"short state\n");exit(1);}
    exact(value,i<n*width?groups[i]:total[i-n*width],stage);
  }
  if(fgetc(f)!=EOF){fprintf(stderr,"long state\n");exit(1);} fclose(f);
}
static void exercise(std::vector<data_t> &data,const char *name,const char *prefix) {
  size_t n=data.size(), groups=n/63;
  linear_param_t p={1,NULL,n,63,groups};
  std::vector<sum_t> got(groups),ref(groups);
  linear_regression(groups,data.data(),got.data());
  long double sx=0,sy=0,sxy=0,sxx=0;
  for(size_t g=0;g<groups;++g) {
    float leaves[4][63];
    long double direct[4]={};
    for(int j=0;j<63;++j) {
      const data_t &v=data[g*63+j];
      leaves[0][j]=v.x; leaves[1][j]=v.y;
      leaves[2][j]=v.x*v.y; leaves[3][j]=v.x*v.x;
      direct[0]+=v.x;direct[1]+=v.y;
      direct[2]+=(long double)v.x*v.y;direct[3]+=(long double)v.x*v.x;
    }
    float vals[4];
    for(int k=0;k<4;++k) {
      vals[k]=node(leaves[k],5,0);
      const float actual[4]={got[g].x,got[g].y,got[g].z,got[g].w};
      exact(actual[k],vals[k],"group moments/DAG");
      near(actual[k],direct[k],"group moments/real");
    }
    ref[g]={vals[0],vals[1],vals[2],vals[3]};
    sx+=direct[0];sy+=direct[1];sxy+=direct[2];sxx+=direct[3];
  }
  sum_t sum={};
  for(size_t g=0;g<groups;++g){sum.x+=ref[g].x;sum.y+=ref[g].y;sum.z+=ref[g].z;sum.w+=ref[g].w;}
  near(sum.x,sx,"full sumx");near(sum.y,sy,"full sumy");
  near(sum.z,sxy,"full sumxy");near(sum.w,sxx,"full sumxx");
  double denom=n*sum.w-sum.x*sum.x;
  float a0=(sum.y*sum.w-sum.x*sum.z)/denom;
  float a1=(n*sum.z-sum.x*sum.y)/denom;
  float mean=sum.y/n;
  long double mx=sx/n,my=sy/n,cov=0,var=0;
  for(const data_t &v:data){cov+=((long double)v.x-mx)*((long double)v.y-my);var+=((long double)v.x-mx)*((long double)v.x-mx);}
  long double slope=cov/var, intercept=my-slope*mx;
  near(a0,intercept,"OLS intercept");near(a1,slope,"OLS slope");
  std::vector<rsquared_t> r(groups),rr(groups);
  rsquared(groups,data.data(),mean,{a0,a1},r.data());
  rsquared_t rtotal={};
  long double total_actual=0,total_est=0;
  for(size_t g=0;g<groups;++g) {
    float leaves[2][63];
    for(int j=0;j<63;++j){
      const data_t &v=data[g*63+j];
      float actual=v.y-mean, estimated=v.x*a1+a0-mean;
      leaves[0][j]=actual*actual;leaves[1][j]=estimated*estimated;
      long double act=(long double)v.y-mean, est=(long double)v.x*a1+a0-mean;
      total_actual+=act*act;total_est+=est*est;
    }
    rr[g]={node(leaves[0],5,0),node(leaves[1],5,0)};
    exact(r[g].x,rr[g].x,"R2 actual DAG");exact(r[g].y,rr[g].y,"R2 estimate DAG");
    rtotal.x+=rr[g].x;rtotal.y+=rr[g].y;
  }
  near(rtotal.x,total_actual,"R2 actual/real");near(rtotal.y,total_est,"R2 estimate/real");
  float ratio=rtotal.y/rtotal.x*100;
  near(ratio,total_est/total_actual*100,"R2 ratio/real before source integer truncation");
  result_t parallel={},iterative={};
  parallelized_regression(&p,data.data(),&parallel);
  iterative_regression(&p,data.data(),&iterative);
  exact(parallel.a0,a0,"a0 source formula");exact(parallel.a1,a1,"a1 source formula");
  if(parallel.rsquared!=(int)ratio){fprintf(stderr,"FAIL R2 integer\n");exit(1);}++checks;
  // Literal FP32 CPU left-fold baseline; not used as independent math oracle.
  sum_t it={};
  for(const data_t &v:data){it.x+=v.x;it.y+=v.y;it.z+=v.x*v.y;it.w+=powf(v.x,2.f);}
  double det=n*it.w-powf(it.x,2.f);
  float ia0=(it.y*it.w-it.x*it.z)/det, ia1=(n*it.z-it.x*it.y)/det;
  exact(iterative.a0,ia0,"iterative source a0");exact(iterative.a1,ia1,"iterative source a1");
  near(iterative.a0,intercept,"iterative independent intercept");
  near(iterative.a1,slope,"iterative independent slope");
  rsquared_t ir={};float imean=it.y/n;
  for(const data_t &v:data){ir.x+=powf(v.y-imean,2.f);float est=v.x*ia1+ia0;ir.y+=powf(est-imean,2.f);}
  if(iterative.rsquared!=(int)(ir.y/ir.x*100)){fprintf(stderr,"FAIL iterative R2\n");exit(1);}++checks;
  file_exact(prefix,"parallel_sum",(float*)ref.data(),groups,4,(float*)&sum);
  file_exact(prefix,"parallel_r2",(float*)rr.data(),groups,2,(float*)&rtotal);
  file_exact(prefix,"iterative_sum",NULL,0,4,(float*)&it);
  file_exact(prefix,"iterative_r2",NULL,0,2,(float*)&ir);
  const float coeff[]={a0,a1,ia0,ia1};
  file_exact(prefix,"coefficients",NULL,0,4,coeff);
  printf("%s n=%zu parallel a0=%.9g a1=%.9g R2int=%d; iterative a0=%.9g a1=%.9g R2int=%d; independent a0=%.18Lg a1=%.18Lg\n",
         name,n,a0,a1,parallel.rsquared,ia0,ia1,iterative.rsquared,intercept,slope);
}
int main(int argc,char **argv) {
  cpu_offset=0;
  if(argc==2 && (!strcmp(argv[1],"degenerate") || !strcmp(argv[1],"constant") ||
                 !strcmp(argv[1],"tail") || !strcmp(argv[1],"nonfinite"))) {
    std::vector<data_t>d(!strcmp(argv[1],"tail")?64:63);
    for(size_t i=0;i<d.size();++i)d[i]={!strcmp(argv[1],"degenerate")?1.f:(float)i,2.f};
    if(!strcmp(argv[1],"nonfinite"))d[0].x=INFINITY;
    linear_param_t p={1,NULL,d.size(),63,d.size()/63};result_t r={};
    parallelized_regression(&p,d.data(),&r);
    fprintf(stderr,"FAIL expected rejection\n");return 2;
  }
  std::vector<data_t> line(63);
  for(int j=0;j<63;++j)line[j]={(float)(j-31),(float)(2*(j-31)+3)};
  exercise(line,"known y=2x+3",NULL);
  std::vector<data_t> rounding(126);
  for(int j=0;j<126;++j)rounding[j]={(float)((j%63)-31)*0.03125f,
    (float)((j*17)%43-21)*0.0078125f+0.375f};
  exercise(rounding,"rounding/odd fold-ins",NULL);
  FILE *f=fopen(TEMP_FILENAME,"r");if(!f){perror(TEMP_FILENAME);return 1;}
  std::vector<data_t>d(TEMP_SIZE);double x,y;
  for(size_t i=0;i<d.size();++i){if(fscanf(f,"%lf%lf",&x,&y)!=2)return 1;d[i]={(float)x,(float)y};}
  fclose(f);
  exercise(d,"AUTHENTIC temperature",argc==2?argv[1]:NULL);
  printf("PASS %lu source-DAG/math/full-state checks; worst normalized real error %.12Lg; fixed bound1e-3\n",checks,worst);
}
