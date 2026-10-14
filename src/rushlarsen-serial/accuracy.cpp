#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>
#include "utils.h"
#include "kernels.cpp"

int main()
{
  size_t exact=0; long double max_gate=0;
  for(int n : {1,2,17,257}) {
    std::vector<double> state(size_t(n)*NUM_STATES),reference,params(size_t(n)*NUM_PARAMS);
    init_state_values(state.data(),n); init_parameters_values(params.data(),n);
    for(int i=0;i<n;++i) {
      state[size_t(STATE_V)*n+i]=-100+140.0*i/n;
      state[size_t(STATE_Xr1)*n+i]=0.02+0.5*i/n;
      state[size_t(STATE_Ca_i)*n+i]*=1+0.2*i/n;
      params[size_t(PARAM_g_Na)*n+i]*=1+0.1*i/n;
    }
    reference=state;
    k_forward_rush_larsen(state.data(),0,0,params.data(),n);
    if(memcmp(state.data(),reference.data(),state.size()*sizeof(double))) return 1;
    for(int step=0;step<12;++step) {
      std::vector<double> before=state;
      double dt=step%2?0.002:0.02E-3,t=step*0.001;
      forward_rush_larsen(reference.data(),t,dt,params.data(),n);
      k_forward_rush_larsen(state.data(),t,dt,params.data(),n);
      for(size_t k=0;k<state.size();++k) {
        if(!std::isfinite(state[k]) || memcmp(&state[k],&reference[k],sizeof(double))) return 1;
        ++exact;
      }
      for(int i=0;i<n;++i) {
        long double voltage=before[size_t(STATE_V)*n+i],gate=before[size_t(STATE_Xr1)*n+i];
        // Independent steady-state exponential solution, not source derivative update.
        long double infinity=1/(1+expl(-(voltage+26)/7));
        long double tau=450/(1+expl(-(voltage+45)/10))*6/(1+expl((voltage+30)/11.5L));
        long double expected=infinity+(gate-infinity)*expl(-dt/tau);
        long double difference=fabsl(state[size_t(STATE_Xr1)*n+i]-expected);
        if(difference>1e-12L) return 1;
        max_gate=fmaxl(max_gate,difference);
      }
    }
  }
  printf("PASS: %zu exact actual-source CPU state updates, zero-dt identity and heterogeneous nodes; independent closed-form Xr1 maximum absolute error%.12Lg <=1e-12\n",exact,max_gate);
}
