// TEST ONLY. Closed finite linear operator + ray/rectangle math, not the
// production lane loops, scan recurrence, interpolation expression or atan/cos.
#include "math_oracle.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>
static uint64_t checks;
static long double worst;
static void close_math(long double actual,long double expected,const char *field) {
  ++checks;long double error=fabsl(actual-expected)/std::max(1.L,fabsl(expected));
  worst=std::max(worst,error);
  // Fixed runbook fallback, declared before first test: no source tolerance.
  if(!isfinite(actual)||!isfinite(expected)||error>1e-3L) {
    fprintf(stderr,"FAIL math %s actual%.18Lg expected%.18Lg normalized%.9Lg\n",field,actual,expected,error);exit(1);
  }
}
static bool read_vector(FILE*f,std::vector<double>&v,size_t n) {
  v.resize(n);return fread(v.data(),sizeof(double),n,f)==n;
}
bool ddbp_read_state(const char *path,DdbpState&s) {
  FILE*f=fopen(path,"rb");if(!f){perror(path);return false;}
  bool ok=fread(s.dims,sizeof(uint64_t),7,f)==7 && fread(s.g,sizeof(double),8,f)==8;
  size_t x=s.dims[0],y=s.dims[1],z=s.dims[2],u=s.dims[3],v=s.dims[4],p=s.dims[5];
  if(!ok||!x||!y||!z||!u||!v||!p||x*y*z>INT32_MAX){fclose(f);return false;}
  ok=read_vector(f,s.volume,x*y*z)&&read_vector(f,s.raw,u*v*p)&&
    read_vector(f,s.integrated,(u+1)*(v+1)*p)&&read_vector(f,s.slice,(x+1)*(y+1))&&
    read_vector(f,s.detX,u+1)&&read_vector(f,s.detY,v+1)&&read_vector(f,s.detZ,v+1)&&
    read_vector(f,s.objX,x+1)&&read_vector(f,s.objY,y+1)&&read_vector(f,s.objZ,z)&&
    read_vector(f,s.mapX,(u+1)*(v+1))&&read_vector(f,s.mapY,v+1)&&
    read_vector(f,s.rotY,v+1)&&read_vector(f,s.rotZ,v+1)&&
    read_vector(f,s.tubeAngle,p)&&read_vector(f,s.detAngle,p);
  ok=ok&&fgetc(f)==EOF&&!ferror(f);fclose(f);return ok;
}
// Exact integer matrix for literal source scan policy, block diagonal with
// untouched gaps: ones ->1,2,4,7. NOT an ideal/global integral image.
long double ddbp_source_integral(const double*raw,int nx,int ny,int np,int row,int col) {
  static const int w[4][4]={{1,0,0,0},{1,1,0,0},{2,1,1,0},{3,2,1,1}};
  int ry=row%9,cy=col%9;
  int rows=ry<4?ry+1:1,cols=cy<4?cy+1:1;
  int r0=ry<4?row-ry:row,c0=cy<4?col-cy:col;
  long double sum=0;
  for(int i=0;i<rows;++i)for(int j=0;j<cols;++j){
    int r=r0+i,c=c0+j;
    if(r>0&&r<=nx&&c>0&&c<=ny)
      sum+=(long double)(ry<4?w[ry][i]:1)*(cy<4?w[cy][j]:1)*
        raw[((size_t)np*nx+r-1)*ny+c-1];
  }
  return sum;
}
static long double ray(long double point,long double z,long double tube,
                       long double tz,long double target) {
  return point+(tube-point)*(target-z)/(tz-z);
}
static double sample(const std::vector<double>&i,int u,int v,long double x,long double y) {
  if(!(x>=0&&x<=u&&y>=0&&y<=v))return 0;
  int a=floorl(x),b=floorl(y);long double fx=x-a,fy=y-b,value=0;
  for(int dx=0;dx<2;++dx)for(int dy=0;dy<2;++dy)
    if(a+dx<=u&&b+dy<=v)value+=(dx?fx:1-fx)*(dy?fy:1-fy)*i[(size_t)(a+dx)*(v+1)+b+dy];
  return (double)value;
}
uint64_t ddbp_math_check(const DdbpState&s,bool full_volume) {
  checks=0;worst=0;
  int x=s.dims[0],y=s.dims[1],z=s.dims[2],u=s.dims[3],v=s.dims[4],p=s.dims[5];
  int first=s.dims[6]?(int)s.dims[6]-1:0,last=s.dims[6]?first+1:p;
  double dx=s.g[0],dy=s.g[1],dz=s.g[2],du=s.g[3],dv=s.g[4],dsd=s.g[5],ddr=s.g[6],dag=s.g[7];
  for(int a=0;a<=u;++a)close_math(s.detX[a],(long double)(u-a)*du,"detectorX");
  for(int b=0;b<=v;++b){close_math(s.detY[b],((long double)b-v/2.L)*dv,"detectorY");close_math(s.detZ[b],0,"detectorZ");}
  for(int a=0;a<=x;++a)close_math(s.objX[a],(long double)(x-a)*dx,"objectX");
  for(int b=0;b<=y;++b)close_math(s.objY[b],((long double)b-y/2.L)*dy,"objectY");
  for(int k=0;k<z;++k)close_math(s.objZ[k],dag+((long double)k+.5L)*dz,"objectZ");
  std::vector<double>expected_volume(full_volume?s.volume.size():0,0),integral((size_t)(u+1)*(v+1)),interp((size_t)(x+1)*(y+1));
  const long double pi=acosl(-1.L);
  for(int q=0;q<p;++q){
    close_math(s.tubeAngle[q],-7.5L+(long double)q*15/p,"tube angles");
    close_math(s.detAngle[q],-2.1L+(long double)q*4.2L/p,"detector angles");
    for(int a=0;a<=u;++a)for(int b=0;b<=v;++b){
      long double value=ddbp_source_integral(s.raw.data(),u,v,q,a,b);
      integral[(size_t)a*(v+1)+b]=(double)value;
      close_math(s.integrated[((size_t)q*(u+1)+a)*(v+1)+b],value,"source linear integral operator");
    }
    if(q<first||q>=last)continue;
    long double theta=s.tubeAngle[q]*pi/180,phi=s.detAngle[q]*pi/180;
    long double ty=-(dsd-ddr)*sinl(theta),tz=(dsd-ddr)*cosl(theta)+ddr;
    std::vector<long double>ry(v+1),rz(v+1);
    for(int b=0;b<=v;++b) {
      long double point=((long double)b-v/2.L)*dv;
      ry[b]=point*cosl(phi)+ddr*sinl(phi);
      rz[b]=point*sinl(phi)+ddr*(1-cosl(phi));
      if(q==last-1){close_math(s.rotY[b],ry[b],"rotatedY");close_math(s.rotZ[b],rz[b],"rotatedZ");}
    }
    for(int k=0;k<z;++k){
      long double target=dag+((long double)k+.5L)*dz;
      long double scale=ray(du,rz[0],0,tz,target);
      long double y0=ray(ry[0],rz[0],ty,tz,target);
      if(q==last-1&&k==z-1) {
        for(int a=0;a<=u;++a)for(int b=0;b<=v;++b)
          close_math(s.mapX[(size_t)a*(v+1)+b],ray((long double)(u-a)*du,rz[b],0,tz,target),"mapped fullX");
        for(int b=0;b<=v;++b)close_math(s.mapY[b],ray(ry[b],rz[b],ty,tz,target),"mapped fullY");
      }
      if(!full_volume && !(q==last-1&&k==z-1))continue;
      for(int a=0;a<=x;++a)for(int b=0;b<=y;++b) {
        long double ox=(long double)(x-a)*dx,oy=((long double)b-y/2.L)*dy;
        double value=sample(integral,u,v,u-ox/scale,(oy-y0)/scale);
        interp[(size_t)a*(y+1)+b]=value;
        if(q==last-1&&k==z-1)close_math(s.slice[(size_t)a*(y+1)+b],value,"bilinear full field");
      }
      if(!full_volume)continue;
      // cos(atan(t))=1/sqrt(1+t^2); independent geometric flux weight.
      std::vector<double>fx(x),fy(y);
      for(int a=0;a<x;++a){long double t=(((long double)(x-a)+.5L)*dx)/(tz-target);fx[a]=sqrtl(1+t*t);}
      for(int b=0;b<y;++b){long double t=((((long double)b-y/2.L)+.5L)*dy-ty)/(tz-target);fy[b]=sqrtl(1+t*t);}
      double factor=du*dv*dz/(dx*dy);
      for(int a=0;a<x;++a)for(int b=0;b<y;++b){
        size_t pos=(size_t)a*(y+1)+b;
        double A=interp[pos],B=interp[pos+y+1],C=interp[pos+1],D=interp[pos+y+2];
        double flux=(C==0&&D==0)?0:(D-C)-(B-A);
        expected_volume[((size_t)k*x+a)*y+b]+=flux*factor*fx[a]*fy[b];
      }
    }
  }
  if(full_volume)for(size_t i=0;i<s.volume.size();++i)
    close_math(s.volume[i],(long double)expected_volume[i]/(last-first),"full reconstructed volume/source operator");
  printf("PASS %llu independent ray/linear-operator/rectangle-flux field checks; full_volume=%d worst_normalized=%.12Lg fixedbound1e-3\n",
    (unsigned long long)checks,full_volume,worst);
  return checks;
}
