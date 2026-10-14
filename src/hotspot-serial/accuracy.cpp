#define main benchmark_main
#include "hotspot.cpp"
#undef main
#include <vector>

static bool test(int rows, int cols, int iterations, bool real_data) {
  const int size=rows*cols;
  std::vector<float> temperature(size), power(size), actual(size);
  if (real_data) {
    char tf[]="../data/hotspot/temp_512",pf[]="../data/hotspot/power_512";
    readinput(temperature.data(),rows,cols,tf);
    readinput(power.data(),rows,cols,pf);
  } else {
    for (int i=0;i<size;++i) { temperature[i]=60.f+(i%7); power[i]=i%11; }
  }
  const float height=chip_height/rows, width=chip_width/cols;
  const float cap=FACTOR_CHIP*SPEC_HEAT_SI*t_chip*width*height;
  const float rx=width/(2.f*K_SI*t_chip*height);
  const float ry=height/(2.f*K_SI*t_chip*width);
  const float rz=t_chip/(K_SI*height*width);
  const float slope=MAX_PD/(FACTOR_CHIP*t_chip*SPEC_HEAT_SI);
  const float dt=PRECISION/slope;
  const float factor=dt/cap, gx=1.f/rx, gy=1.f/ry, gz=1.f/rz;
  std::vector<double> expected(temperature.begin(),temperature.end()), next(size);
  for (int step=0;step<iterations;++step) {
    device_stencil(temperature.data(),actual.data(),power.data(),rows,cols,factor,gx,gy,gz);
    temperature.swap(actual);
    for (int i=0;i<size;++i) {
      const int row=i/cols,col=i%cols;
      const int north=row ? i-cols : i;
      const int south=row+1<rows ? i+cols : i;
      const int west=col ? i-1 : i;
      const int east=col+1<cols ? i+1 : i;
      // Independent heat-balance fluxes, not the production stencil routine.
      double flux=power[i];
      flux+=(expected[north]-expected[i])*gy;
      flux+=(expected[south]-expected[i])*gy;
      flux+=(expected[west]-expected[i])*gx;
      flux+=(expected[east]-expected[i])*gx;
      flux+=(80.-expected[i])*gz;
      next[i]=expected[i]+factor*flux;
    }
    expected.swap(next);
  }
  double maximum=0.;
  for (int i=0;i<size;++i) {
    const double e=std::fabs(temperature[i]-expected[i]);
    maximum=std::max(maximum,e);
    if (!std::isfinite(temperature[i]) || e>1e-3) {
      printf("FAIL independent heat balance index%d error%g\n",i,e); return false;
    }
  }
  printf("PASS independent heat balance %dx%d/%d steps, max absolute error %g\n",rows,cols,iterations,maximum);
  return true;
}
int main(int argc,char**) {
  if (argc>1) return test(512,512,200,true) ? 0 : 1;
  return test(1,1,7,false) && test(3,5,9,false) && test(7,4,11,false) ? 0 : 1;
}
