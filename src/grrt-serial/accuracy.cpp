#define main benchmark_main
#include "main.cpp"
#undef main

int main() {
  size_t checked=0;
  double maximum=0.;
  // Analytic solution of the source ODE after A=L=kappa=ptheta=0:
  // r'=1, pr=-r/(r-2), t'=-r/(r-2), angular coordinates fixed.
  for (double radius : {10.,31.,100.}) for (double requested : {.125,.5,-.25}) {
    double Variables[VarNUM]={},VariablesIn[VarINNUM]={};
    double y[N]={radius,.7,.3,2.,-radius/(radius-2.),0.};
    double dydx[N],scale[N],accepted;
    geodesic(Variables,VariablesIn,y,dydx);
    for (int i=0;i<N;++i) scale[i]=fabs(y[i])+fabs(dydx[i]*requested)+1e-3;
    const double next=rk5(Variables,VariablesIn,y,dydx,requested,1e14,scale,&accepted);
    const double end_radius=radius+accepted;
    const double expected[N]={end_radius,.7,.3,
      2.-accepted-2.*log((end_radius-2.)/(radius-2.)),
      -end_radius/(end_radius-2.),0.};
    if (!std::isfinite(next) || accepted==0.) return 1;
    for (int i=0;i<N;++i) {
      const double error=fabs(y[i]-expected[i]);
      if (error>maximum) maximum=error;
      if (!std::isfinite(y[i]) || error>1e-10*fmax(1.,fabs(expected[i]))) {
        printf("FAIL analytic radial RK coordinate%d: %g versus %.12g\n",i,y[i],expected[i]); return 1;
      }
      ++checked;
    }
    if (ISCO(VariablesIn)!=6.f) return 1;
    const double redshift=task1fun_GetZ(Variables,VariablesIn,y);
    const double expected_z=1./sqrt(1.-3./end_radius);
    if (fabs(redshift-expected_z)>1e-12) return 1;
    ++checked;
  }
  printf("PASS %zu independent radial RK/redshift/ISCO coordinates, max error %g\n",checked,maximum);
  return 0;
}
