#include "kernel.h"
#include <climits>
// Modified source: every logical team/lane, shared table readiness and defined
// float/int bit reads. Source GPLv3 LICENSE retained. Authorized FP64 physical
// intermediates/accumulation retain the force equations and input/noise values.
#define n_type 32
void bond_wlcpowallvisc(
             r64* __restrict force_x,
             r64* __restrict force_y,
             r64* __restrict force_z,
    const float4* __restrict coord_merged,
    const float4* __restrict veloc,
    const int*  __restrict nbond,
    const int2* __restrict bonds,
    const r64* __restrict bond_r0,
    const r32* __restrict temp_global,
    const r32* __restrict r0_global,
    const r32* __restrict mu_targ_global,
    const r32* __restrict qp_global,
    const r32* __restrict gamc_global,
    const r32* __restrict gamt_global,
    const r32* __restrict sigc_global,
    const r32* __restrict sigt_global,
    const float3 period,
    const int padding,
    const int n_local,
    const int teams,
    const int blocks )
{
  if(teams<=0||blocks<=0||teams>INT_MAX/blocks||padding<=0||n_local<0)
    throw std::invalid_argument("Invalid WLCPOW logical geometry");
  for(int blockIdx_x=0;blockIdx_x<teams;++blockIdx_x){
    r32 shared_data[(n_type+1)*8];
    {

      r32* temp    = &shared_data[0];
      r32* r0      = &shared_data[1*(n_type+1)];
      r32* mu_targ = &shared_data[2*(n_type+1)];
      r32* qp      = &shared_data[3*(n_type+1)];
      r32* gamc    = &shared_data[4*(n_type+1)];
      r32* gamt    = &shared_data[5*(n_type+1)];
      r32* sigc    = &shared_data[6*(n_type+1)];
      r32* sigt    = &shared_data[7*(n_type+1)];

      for(int threadIdx_x=0;threadIdx_x<blocks;++threadIdx_x)
      for ( int i = threadIdx_x; i < n_type + 1; i += blocks ) {
        temp[i]    = temp_global[i];
        r0[i]      = r0_global[i];
        mu_targ[i] = mu_targ_global[i];
        qp[i]      = qp_global[i];
        gamc[i]    = gamc_global[i];
        gamt[i]    = gamt_global[i];
        sigc[i]    = sigc_global[i];
        sigt[i]    = sigt_global[i];
      }

      // Whole shared-table load complete before any lane reads it.
      for(int threadIdx_x=0;threadIdx_x<blocks;++threadIdx_x)
      for( int i = blockIdx_x * blocks + threadIdx_x;
               i < n_local ; i += teams * blocks ) {

        int n = nbond[i];
        float4 coord1 = coord_merged[i];
        float4 veloc1 = veloc[i];
        r64 fxi = 0.0, fyi = 0.0, fzi = 0.0;

        for( int p = 0; p < n; p++ ) {
          int j = bonds[ i + p*padding ].x;
          int type = bonds[ i + p*padding ].y;
          float4 coord2 = coord_merged[j];
          r32 delx = minimum_image( coord1.x - coord2.x, period.x );
          r32 dely = minimum_image( coord1.y - coord2.y, period.y );
          r32 delz = minimum_image( coord1.z - coord2.z, period.z );
          float4 veloc2 = veloc[j];
          r32 dvx = veloc1.x - veloc2.x;
          r32 dvy = veloc1.y - veloc2.y;
          r32 dvz = veloc1.z - veloc2.z;

          // Preserve the original effective FP32 rest-length input. Physical
          // intermediates and directed-bond accumulation use FP64 to avoid
          // cancellation amplification; input storage and RNG/noise stay FP32.
          const r64 l0 = r32(bond_r0[ i + p*padding ]);
          r64 ra = std::sqrt(r64(delx)*delx + r64(dely)*dely + r64(delz)*delz);
          r64 lmax = l0*r0[type];
          r64 rr = 1.0/r0[type];
          r64 sr = (1.0-rr)*(1.0-rr);
          r64 kph = std::pow(l0,r64(qp[type]))*temp[type]*(0.25/sr-0.25+rr);
          // mu is described in the papers; retain the original 0.433f value.
          r64 mu = 0.433f*(
             temp[type]*(-0.25/sr + 0.25 +
             0.5*rr/(sr*(1.0-rr)))/(lmax*rr) +
             kph*(r64(qp[type])+1.0)/std::pow(l0,r64(qp[type])+1.0));
          r64 lambda = mu/mu_targ[type];
          kph = kph/lambda;
          rr = ra/lmax;
          r64 rlogarg = std::pow(ra,r64(qp[type])+1.0);
          r64 vv = (r64(delx)*dvx + r64(dely)*dvy + r64(delz)*dvz)/ra;

          if (rr >= 0.99) rr = 0.99f;
          if (rlogarg < 0.01) rlogarg = 0.01f;

          r64 noise_trace, noise_x, noise_y, noise_z;
          r32 ww[3][3];

          for (int tes=0; tes<3; tes++) {
            for (int see=0; see<3; see++) {
              int v1 = wlcpow_velocity_key(veloc1.w);
              int v2 = wlcpow_velocity_key(veloc2.w);
              ww[tes][see] = gaussian_TEA_fast(4,v1 > v2, v1+tes, v2+see);
            }
          }

          // Gaussian draws above retain their original FP32 values/order.
          noise_trace = (r64(ww[0][0])+ww[1][1]+ww[2][2])/3.0;
          noise_x = (r64(ww[0][0])-noise_trace)*delx + 0.5*(r64(ww[0][1])+ww[1][0])*dely + 0.5*(r64(ww[0][2])+ww[2][0])*delz;
          noise_y = 0.5*(r64(ww[1][0])+ww[0][1])*delx + (r64(ww[1][1])-noise_trace)*dely + 0.5*(r64(ww[1][2])+ww[2][1])*delz;
          noise_z = 0.5*(r64(ww[2][0])+ww[0][2])*delx + 0.5*(r64(ww[2][1])+ww[1][2])*dely + (r64(ww[2][2])-noise_trace)*delz;

          r64 fforce = -r64(temp[type])*(0.25/(1.0-rr)/(1.0-rr)-0.25+rr)/lambda/ra +
                       kph/rlogarg + (r64(sigc[type])*noise_trace - r64(gamc[type])*vv)/ra;
          r64 fxij = r64(delx)*fforce - r64(gamt[type])*dvx + r64(sigt[type])*noise_x/ra;
          r64 fyij = r64(dely)*fforce - r64(gamt[type])*dvy + r64(sigt[type])*noise_y/ra;
          r64 fzij = r64(delz)*fforce - r64(gamt[type])*dvz + r64(sigt[type])*noise_z/ra;

          fxi += fxij;
          fyi += fyij;
          fzi += fzij;
        }
        force_x[i] += fxi;
        force_y[i] += fyi;
        force_z[i] += fzi;
      }
    }
  }
}
