#define TSA_NO_MAIN
#include "main.cpp"
#include "source_cpu.h"
#include "math_oracle.h"
#include <vector>
#include <limits>
#include <stdint.h>

static unsigned long long checks, compared, steps;
static void require(bool ok,const char *what) {
  ++checks;
  if (!ok) { fprintf(stderr,"FAIL %s check=%llu\n",what,checks); exit(1); }
}
static void fixture_float(int width,int height,int repeat,int mode) {
  const int n=width*height;
  std::vector<float> r(n+2, std::numeric_limits<float>::quiet_NaN()), im=r, r2=r, im2=r;
  std::vector<float> expected_r(n),expected_i(n);
  float a=cos(0.02),b=sin(0.02);
  if (mode==1) { a=0; b=1; }
  if (mode==2) { a=1; b=0; }
  init_p<float>(r.data()+1,im.data()+1,width,height);
  source_init_float(expected_r.data(),expected_i.data(),width,height);
  std::vector<std::complex<long double>> math=math_gaussian(width,height);
  for (int k=0;k<n;++k) {
    require(memcmp(&r[k+1],&expected_r[k],sizeof(float))==0 &&
            memcmp(&im[k+1],&expected_i[k],sizeof(float))==0,"literal source Gaussian initialization bits");
    require(fabsl(r[k+1]-math[k].real())<=1e-3L &&
            fabsl(im[k+1]-math[k].imag())<=1e-3L,"independent analytic Gaussian");
  }
  if (mode) for (int k=0;k<n;++k) {
    r[k+1]=expected_r[k]=(float)((k*17%41)-20)/16;
    im[k+1]=expected_i[k]=(float)((k*29%43)-21)/16;
    math[k]={r[k+1],im[k+1]};
  }
  int teamX=(width+9)/10,teamY=(height+87)/88;
  // Separate geometric ownership count, every output exactly once, no tails lost.
  std::vector<unsigned char> ownership(n,0);
  for (int gy=0;gy<teamY;++gy) for (int gx=0;gx<teamX;++gx)
    for (int y=gy*88; y<(gy+1)*88 && y<height; ++y)
      for (int x=gx*10; x<(gx+1)*10 && x<width; ++x) ++ownership[y*width+x];
  for (int k=0;k<n;++k) require(ownership[k]==1,"independent tile geometry covers point exactly once");
  for(int rep=0;rep<repeat;++rep) {
    kernel<float,1,16,96,3,4,16>(teamX,teamY,a,b,width,height,
         r.data()+1,im.data()+1,r2.data()+1,im2.data()+1);
    source_step_float(expected_r.data(),expected_i.data(),a,b,width,height);
    math_step(math,width,height,a,b);
    r.swap(r2); im.swap(im2);
    require(std::isnan(r.front()) && std::isnan(r.back()) &&
            std::isnan(im.front()) && std::isnan(im.back()),"output guards unchanged");
    for(int k=0;k<n;++k) {
      require(std::isfinite(r[k+1]) && std::isfinite(im[k+1]),"every actual point written finite");
      if (memcmp(&r[k+1],&expected_r[k],sizeof(float)) ||
          memcmp(&im[k+1],&expected_i[k],sizeof(float))) {
        fprintf(stderr,"float shape%d x%d repeat%d point%d actual%.17g,%.17g source%.17g,%.17g\n",
                width,height,rep,k,(double)r[k+1],(double)im[k+1],(double)expected_r[k],(double)expected_i[k]);
        require(false,"exact literal source pair body full arrays");
      }
      require(true,"exact literal source pair body full arrays");
      require(fabsl(r[k+1]-math[k].real())<=1e-3L &&
              fabsl(im[k+1]-math[k].imag())<=1e-3L,"independent out-of-place complex matrix field");
      ++compared;
    }
    ++steps;
  }
}
static void pairs_float() {
  float r[96][16],im[96][16];
  for (int direction=0;direction<4;++direction)
    for (int local=0;local<96;++local) for (int column=0;column<16;++column)
      for(int global: {-1,0,1,2,22,23,24}) {
        for(int y=0;y<96;++y) for(int x=0;x<16;++x) {r[y][x]=5;im[y][x]=7;}
        float cell_r=2,cell_i=3;
        bool vertical=direction<2,back=direction%2;
        bool valid=global>=(back?1:0) && global<24-1+(back?1:0) &&
                   (vertical?local:column)>=(back?1:0) &&
                   (vertical?local:column)<(vertical?96:16)-1+(back?1:0);
        switch(direction) {
          case 0: trotter_vert_pair<float,16,96,3,4,0>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
          case 1: trotter_vert_pair<float,16,96,3,4,1>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
          case 2: trotter_horz_pair<float,16,96,3,4,0>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
          case 3: trotter_horz_pair<float,16,96,3,4,1>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
        }
        require(cell_r==(valid?-7:2) && cell_i==(valid?5:3),"known i-swap pair/corner/physical boundary");
        if (valid) {
          int py=local+(vertical?(back?-1:1):0),px=column+(vertical?0:(back?-1:1));
          require(r[py][px]==-3 && im[py][px]==2,"known peer i-swap result");
          require(cell_r*cell_r+cell_i*cell_i+r[py][px]*r[py][px]+im[py][px]*im[py][px]==87,
                  "independent pair norm preservation");
        }
      }
}
static void fixture_double(int width,int height,int repeat,int mode) {
  const int n=width*height;
  std::vector<double> r(n+2, std::numeric_limits<double>::quiet_NaN()), im=r, r2=r, im2=r;
  std::vector<double> expected_r(n),expected_i(n);
  double a=cos(0.02),b=sin(0.02);
  if (mode==1) { a=0; b=1; }
  if (mode==2) { a=1; b=0; }
  init_p<double>(r.data()+1,im.data()+1,width,height);
  source_init_double(expected_r.data(),expected_i.data(),width,height);
  std::vector<std::complex<long double>> math=math_gaussian(width,height);
  for (int k=0;k<n;++k) {
    require(memcmp(&r[k+1],&expected_r[k],sizeof(double))==0 &&
            memcmp(&im[k+1],&expected_i[k],sizeof(double))==0,"literal source Gaussian initialization bits");
    require(fabsl(r[k+1]-math[k].real())<=1e-3L &&
            fabsl(im[k+1]-math[k].imag())<=1e-3L,"independent analytic Gaussian");
  }
  if (mode) for (int k=0;k<n;++k) {
    r[k+1]=expected_r[k]=(double)((k*17%41)-20)/16;
    im[k+1]=expected_i[k]=(double)((k*29%43)-21)/16;
    math[k]={r[k+1],im[k+1]};
  }
  int teamX=(width+9)/10,teamY=(height+23)/24;
  // Separate geometric ownership count, every output exactly once, no tails lost.
  std::vector<unsigned char> ownership(n,0);
  for (int gy=0;gy<teamY;++gy) for (int gx=0;gx<teamX;++gx)
    for (int y=gy*24; y<(gy+1)*24 && y<height; ++y)
      for (int x=gx*10; x<(gx+1)*10 && x<width; ++x) ++ownership[y*width+x];
  for (int k=0;k<n;++k) require(ownership[k]==1,"independent tile geometry covers point exactly once");
  for(int rep=0;rep<repeat;++rep) {
    kernel<double,1,16,32,3,4,16>(teamX,teamY,a,b,width,height,
         r.data()+1,im.data()+1,r2.data()+1,im2.data()+1);
    source_step_double(expected_r.data(),expected_i.data(),a,b,width,height);
    math_step(math,width,height,a,b);
    r.swap(r2); im.swap(im2);
    require(std::isnan(r.front()) && std::isnan(r.back()) &&
            std::isnan(im.front()) && std::isnan(im.back()),"output guards unchanged");
    for(int k=0;k<n;++k) {
      require(std::isfinite(r[k+1]) && std::isfinite(im[k+1]),"every actual point written finite");
      if (memcmp(&r[k+1],&expected_r[k],sizeof(double)) ||
          memcmp(&im[k+1],&expected_i[k],sizeof(double))) {
        fprintf(stderr,"double shape%d x%d repeat%d point%d actual%.17g,%.17g source%.17g,%.17g\n",
                width,height,rep,k,(double)r[k+1],(double)im[k+1],(double)expected_r[k],(double)expected_i[k]);
        require(false,"exact literal source pair body full arrays");
      }
      require(true,"exact literal source pair body full arrays");
      require(fabsl(r[k+1]-math[k].real())<=1e-3L &&
              fabsl(im[k+1]-math[k].imag())<=1e-3L,"independent out-of-place complex matrix field");
      ++compared;
    }
    ++steps;
  }
}
static void pairs_double() {
  double r[32][16],im[32][16];
  for (int direction=0;direction<4;++direction)
    for (int local=0;local<32;++local) for (int column=0;column<16;++column)
      for(int global: {-1,0,1,2,22,23,24}) {
        for(int y=0;y<32;++y) for(int x=0;x<16;++x) {r[y][x]=5;im[y][x]=7;}
        double cell_r=2,cell_i=3;
        bool vertical=direction<2,back=direction%2;
        bool valid=global>=(back?1:0) && global<24-1+(back?1:0) &&
                   (vertical?local:column)>=(back?1:0) &&
                   (vertical?local:column)<(vertical?32:16)-1+(back?1:0);
        switch(direction) {
          case 0: trotter_vert_pair<double,16,32,3,4,0>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
          case 1: trotter_vert_pair<double,16,32,3,4,1>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
          case 2: trotter_horz_pair<double,16,32,3,4,0>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
          case 3: trotter_horz_pair<double,16,32,3,4,1>(0,1,24,24,cell_r,cell_i,column,local,global,r,im); break;
        }
        require(cell_r==(valid?-7:2) && cell_i==(valid?5:3),"known i-swap pair/corner/physical boundary");
        if (valid) {
          int py=local+(vertical?(back?-1:1):0),px=column+(vertical?0:(back?-1:1));
          require(r[py][px]==-3 && im[py][px]==2,"known peer i-swap result");
          require(cell_r*cell_r+cell_i*cell_i+r[py][px]*r[py][px]+im[py][px]*im[py][px]==87,
                  "independent pair norm preservation");
        }
      }
}
int main() {
  pairs_float(); pairs_double();
  const int shapes[][2]={{1,1},{1,2},{2,1},{2,2},{3,5},{9,23},{10,24},{11,25},
                        {15,31},{16,32},{17,33},{19,87},{20,88},{21,89},{31,95},{33,97},{107,103}};
  for(const auto &shape:shapes) for(int mode=0;mode<3;++mode) {
    fixture_float(shape[0],shape[1],3,mode);
    fixture_double(shape[0],shape[1],3,mode);
  }
  // Actual original shape (one physical step diagnostic, NOT standard repeats).
  fixture_float(1024,1024,1,0);
  fixture_double(1024,1024,1,0);
  std::vector<std::complex<long double>> pair={{1,2},{3,4}};
  long double a=cosl(.02L),b=sinl(.02L);
  math_step(pair,2,1,a,b);
  std::complex<long double> expected=(a*a-b*b)*std::complex<long double>(1,2)+
      std::complex<long double>(0,2*a*b)*std::complex<long double>(3,4);
  require(std::abs(pair[0]-expected)<1e-15L,"known two-cell closed-form squared rotation");
  printf("PASS %llu checks, %llu full-array point comparisons, %llu physical fixture steps\n",checks,compared,steps);
}
