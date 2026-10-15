// Test-only literal source arithmetic and independent long-double pair math.
#include <math.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>
#include "kernel.h"
static unsigned long long checks=0;static long double worst=0;
static void check_float(int m,int n,int mode){
  std::vector<float>a(2*m),b(2*n),sa(m),sb(n);
  for(int i=0;i<m;++i){a[i]=mode==0?1:float((i%13)-6)/8;a[i+m]=mode==0?1:float((i%9)-4)/4;sa[i]=mode==0?1:float(1+i%5)/4;}
  for(int j=0;j<n;++j){b[j]=mode==0?0:float((j%11)-5)/7;b[j+n]=mode==0?0:float((j%7)-3)/3;sb[j]=mode==0?1:float(2+j%7)/5;}
  int gx=(m+127)/128,gy=(n+31)/32,groups=gx*gy;
  std::vector<float>out(groups+2,float(-73)),source(groups);
  for(int by=0;by<gy;++by)for(int bx=0;bx<gx;++bx){
    float group=0;
    for(int ty=0;ty<8;++ty)for(int tx=0;tx<32;++tx){
      float lane=0;
      for(int ti=0;ti<4;++ti)for(int tj=0;tj<4;++tj){int x=bx*128+tx+ti*32,y=by*32+ty+tj*8;
        if(x<m&&y<n){float dist=0;
          for(int d=0;d<2;++d)dist+=(a[x+d*m]-b[y+d*n])*(a[x+d*m]-b[y+d*n]);
          lane+=exp(-dist/(sa[x]+sb[y]));
        }
      }
      group+=lane;
    }
    source[by*gx+bx]=group;
  }
  for(int rep=0;rep<3;++rep){
    distance<float>(a.data(),b.data(),m,n,sa.data(),sb.data(),out.data()+1);
    assert(out.front()==-73&&out.back()==-73);
    assert(memcmp(source.data(),out.data()+1,groups*sizeof(float))==0);
    float source_sum=0;for(float x:source)source_sum+=x;
    float actual=reduce_cross_term<float>(out.data()+1,m,n,groups);
    assert(memcmp(&actual,&source_sum,sizeof(actual))==0);checks+=groups+1;
  }
  long double total=0;
  for(int by=0;by<gy;++by)for(int bx=0;bx<gx;++bx){long double expected=0;
    for(int x=bx*128;x<std::min(m,(bx+1)*128);++x)for(int y=by*32;y<std::min(n,(by+1)*32);++y){
      long double dx=(long double)a[x]-b[y],dy=(long double)a[x+m]-b[y+n];
      expected+=expl(-(dx*dx+dy*dy)/((long double)sa[x]+sb[y]));++checks;
    }
    long double error=fabsl(out[1+by*gx+bx]-expected)/fmaxl(1,fabsl(expected));worst=fmaxl(worst,error);
    assert(error<=1e-3L);total+=expected;
  }
  float actual=reduce_cross_term<float>(out.data()+1,m,n,groups);
  assert(fabsl(actual-total)<=1e-3L*fmaxl(1,fabsl(total)));
}
static void check_double(int m,int n,int mode){
  std::vector<double>a(2*m),b(2*n),sa(m),sb(n);
  for(int i=0;i<m;++i){a[i]=mode==0?1:double((i%13)-6)/8;a[i+m]=mode==0?1:double((i%9)-4)/4;sa[i]=mode==0?1:double(1+i%5)/4;}
  for(int j=0;j<n;++j){b[j]=mode==0?0:double((j%11)-5)/7;b[j+n]=mode==0?0:double((j%7)-3)/3;sb[j]=mode==0?1:double(2+j%7)/5;}
  int gx=(m+127)/128,gy=(n+31)/32,groups=gx*gy;
  std::vector<double>out(groups+2,double(-73)),source(groups);
  for(int by=0;by<gy;++by)for(int bx=0;bx<gx;++bx){
    double group=0;
    for(int ty=0;ty<8;++ty)for(int tx=0;tx<32;++tx){
      double lane=0;
      for(int ti=0;ti<4;++ti)for(int tj=0;tj<4;++tj){int x=bx*128+tx+ti*32,y=by*32+ty+tj*8;
        if(x<m&&y<n){double dist=0;
          for(int d=0;d<2;++d)dist+=(a[x+d*m]-b[y+d*n])*(a[x+d*m]-b[y+d*n]);
          lane+=exp(-dist/(sa[x]+sb[y]));
        }
      }
      group+=lane;
    }
    source[by*gx+bx]=group;
  }
  for(int rep=0;rep<3;++rep){
    distance<double>(a.data(),b.data(),m,n,sa.data(),sb.data(),out.data()+1);
    assert(out.front()==-73&&out.back()==-73);
    assert(memcmp(source.data(),out.data()+1,groups*sizeof(double))==0);
    double source_sum=0;for(double x:source)source_sum+=x;
    double actual=reduce_cross_term<double>(out.data()+1,m,n,groups);
    assert(memcmp(&actual,&source_sum,sizeof(actual))==0);checks+=groups+1;
  }
  long double total=0;
  for(int by=0;by<gy;++by)for(int bx=0;bx<gx;++bx){long double expected=0;
    for(int x=bx*128;x<std::min(m,(bx+1)*128);++x)for(int y=by*32;y<std::min(n,(by+1)*32);++y){
      long double dx=(long double)a[x]-b[y],dy=(long double)a[x+m]-b[y+n];
      expected+=expl(-(dx*dx+dy*dy)/((long double)sa[x]+sb[y]));++checks;
    }
    long double error=fabsl(out[1+by*gx+bx]-expected)/fmaxl(1,fabsl(expected));worst=fmaxl(worst,error);
    assert(error<=1e-3L);total+=expected;
  }
  double actual=reduce_cross_term<double>(out.data()+1,m,n,groups);
  assert(fabsl(actual-total)<=1e-3L*fmaxl(1,fabsl(total)));
}
int main(){
  for(int m:{1,31,32,33,127,128,129,255,256,257})for(int n:{1,31,32,33,127,128,129})for(int mode=0;mode<2;++mode){check_float(m,n,mode);check_double(m,n,mode);}
  printf("PASS %llu literal-source/independent-longdouble pair/group/reduction/canary checks;280precision-shape-cases/3reps; worstscaled=%Lg fixedbound1e-3\n",checks,worst);
}
