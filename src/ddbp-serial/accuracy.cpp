#ifndef DDBP_IMPLEMENTATION
#define DDBP_IMPLEMENTATION "main.cpp"
#endif
#define main ddbp_original_default_main
#include DDBP_IMPLEMENTATION
#undef main
#include <vector>
#include <algorithm>
#include "math_oracle.h"
static uint64_t fixture_checks;
static void require_close(double a,long double b,const char *label) {
  ++fixture_checks;
  if(!isfinite(a)||fabsl(a-b)>1e-3L*std::max(1.L,fabsl(b))) {
    fprintf(stderr,"FAIL fixture %s %.17g %.18Lg\n",label,a,b);exit(1);
  }
}
static void scan_fixtures() {
  double ones[4]={1,1,1,1};const double expected[4]={1,2,4,7};
  img_integration_kernel(ones,4,1,true,0,0,1,1,1,1,4,1,4,1);
  for(int i=0;i<4;++i)require_close(ones[i],expected[i],"literal X source operator");
  for(double &v:ones)v=1;
  img_integration_kernel(ones,1,4,false,0,0,1,1,1,1,4,4,1,1);
  for(int i=0;i<4;++i)require_close(ones[i],expected[i],"literal Y source operator");
  const int u=17,v=19,p=3;
  std::vector<double>raw(u*v*p),image((u+1)*(v+1)*p,0);
  for(size_t i=0;i<raw.size();++i)raw[i]=(i%31)*.03125;
  for(int q=0;q<p;++q)for(int a=1;a<=u;++a)for(int b=1;b<=v;++b)
    image[((q*(u+1))+a)*(v+1)+b]=raw[(q*u+a-1)*v+b-1];
  int gx=ceilf((float)(v+1)/7),gz=ceilf((float)p/8);
  for(int k=0;k<(int)ceilf((float)(u+1)/7);++k)
    img_integration_kernel(image.data(),u+1,v+1,true,0,k*9,p,gx*gz,gx,1,256,8,4,8);
  int gy=ceilf((float)(u+1)/7);
  for(int k=0;k<(int)ceilf((float)(v+1)/7);++k)
    img_integration_kernel(image.data(),u+1,v+1,false,k*9,0,p,gy*gz,1,gy,256,4,8,8);
  for(int q=0;q<p;++q)for(int a=0;a<=u;++a)for(int b=0;b<=v;++b)
    require_close(image[((q*(u+1))+a)*(v+1)+b],
      ddbp_source_integral(raw.data(),u,v,q,a,b),"all teams/tails/gaps matrix");
}
static void interpolation_fixture() {
  double proj[16],out[9],x[3]={2.5,1.5,.5},y[3]={.25,1.25,2.25},mx[1]={1},my[1]={0};
  for(int a=0;a<4;++a)for(int b=0;b<4;++b)proj[a*4+b]=2*a+3*b+5;
  bilinear_interpolation_kernel(out,proj,x,y,mx,my,3,3,4,4,3,3,0);
  for(int a=0;a<3;++a)for(int b=0;b<3;++b)
    require_close(out[a*3+b],2*(3-x[a])+3*y[b]+5,"affine bilinear");
  x[0]=3.25;
  bilinear_interpolation_kernel(out,proj,x,y,mx,my,3,3,4,4,3,3,0);
  for(int b=0;b<3;++b)require_close(out[b],0,"outside detector zero");
  double slice[4]={0,0,0,1},volume[1]={0},obj[1]={0},z[1]={25};
  differentiation_kernel(volume,slice,0,0,700,obj,obj,z,1,1,2,2,1,1,1,1,1,0);
  require_close(volume[0],1+.25L/(675.L*675.L),"rectangle flux/independent angle norm");
}
static void pipeline_case(const char *prefix,int select,bool zero) {
  const int x=11,y=13,z=3,u=9,v=11,p=3;
  std::vector<double>volume(x*y*z),raw(u*v*p),tube(p),det(p);
  srand(123);
  for(double &value:volume)value=(double)rand()/RAND_MAX;
  for(double &value:raw){value=(double)rand()/RAND_MAX;if(zero)value=0;}
  for(int q=0;q<p;++q){tube[q]=-7.5+q*15.0/p;det[q]=-2.1+q*4.2/p;}
  char path[4096];snprintf(path,sizeof(path),"%s.%s.state",prefix,zero?"zero":select==-1?"all":"one");
  if(setenv("DDBP_STATE_DUMP",path,1)){perror("setenv");exit(1);}
  backprojectionDDb(volume.data(),raw.data(),tube.data(),det.data(),select,p,x,y,z,u,v,
    .112,.112,1,.14,.14,700,0,25);
  unsetenv("DDBP_STATE_DUMP");
  DdbpState state={};if(!ddbp_read_state(path,state)){fprintf(stderr,"FAIL read fixture state\n");exit(1);}
  ddbp_math_check(state,true);
  for(size_t i=0;i<volume.size();++i) {
    require_close(volume[i],state.volume[i],"full captured actual fixture field");
    if(zero)require_close(volume[i],0,"zero projections/linearity");
  }
}
int main(int argc,char **argv) {
  if(argc==2&&!strcmp(argv[1],"invalid")) {
    double a[64]={};
    backprojectionDDb(a,a,a,a,0,0,0,0,0,0,0,1,1,1,1,1,700,0,25);
    return 2;
  }
  if(argc!=2){fprintf(stderr,"Usage: accuracy owned-output-prefix | invalid\n");return 1;}
  scan_fixtures();interpolation_fixture();
  pipeline_case(argv[1],-1,false);pipeline_case(argv[1],1,false);pipeline_case(argv[1],-1,true);
  printf("PASS %llu known matrix/affine/flux/zero/full-fixture field checks; independent math separate\n",
    (unsigned long long)fixture_checks);
}
