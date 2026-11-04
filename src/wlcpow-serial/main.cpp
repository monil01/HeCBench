#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <random>
#include <vector>
#include <chrono>
#include "kernel.h"
#include "state_io.h"
#include <cerrno>
#include <climits>
// Modified for serial full-lane execution and safe input/state evidence; GPLv3 LICENSE.
#ifdef WLCPOW_SOURCE_CONTROL
#include "source_cpu.h"
#define kernel_call source_bond_wlcpowallvisc
#else
#define kernel_call bond_wlcpowallvisc
#endif

#define n_type 32

int main(int argc, char* argv[]) try {
  if (argc != 2) {
    printf("Usage: ./%s <repeat>\n", argv[0]);
    return 1;
  }

  char *parse_end=nullptr;errno=0;long parsed=strtol(argv[1],&parse_end,10);
  if(errno||parse_end==argv[1]||*parse_end||parsed<1||parsed>INT_MAX){fprintf(stderr,"Invalid positive WLCPOW repeat\n");return 1;}
  const int repeat=parsed;

  int i;

  // all the values are randomly initialized

  float3 period = {0.5f, 0.5f, 0.5f};
  int padding = 1;
  int n = 1e6;  // problem size

  std::vector<float4> coord_merged_storage(n+1);
  float4 *coord_merged=coord_merged_storage.data();
  std::vector<float4> veloc_storage(n+1);
  float4 *veloc=veloc_storage.data();
  std::vector<int> nbond_storage(n+1);
  int *nbond=nbond_storage.data();

  // set the sizes properly
  std::vector<int2> bonds_storage(n+n+1);
  int2 *bonds=bonds_storage.data();
  std::vector<r64> bond_r0_storage(n+n+1);
  r64 *bond_r0=bond_r0_storage.data();

  std::vector<r64> force_x_storage(n+1);
  r64 *force_x=force_x_storage.data();
  std::vector<r64> force_y_storage(n+1);
  r64 *force_y=force_y_storage.data();
  std::vector<r64> force_z_storage(n+1);
  r64 *force_z=force_z_storage.data();

  std::vector<r32> bond_l0_storage(n+1);
  r32 *bond_l0=bond_l0_storage.data();
  std::vector<r32> temp_storage(n+1);
  r32 *temp=temp_storage.data();
  std::vector<r32> mu_targ_storage(n+1);
  r32 *mu_targ=mu_targ_storage.data();
  std::vector<r32> qp_storage(n+1);
  r32 *qp=qp_storage.data();
  std::vector<r32> gamc_storage(n+1);
  r32 *gamc=gamc_storage.data();
  std::vector<r32> gamt_storage(n+1);
  r32 *gamt=gamt_storage.data();
  std::vector<r32> sigc_storage(n+1);
  r32 *sigc=sigc_storage.data();
  std::vector<r32> sigt_storage(n+1);
  r32 *sigt=sigt_storage.data();

  std::mt19937 g (19937);
  std::uniform_real_distribution<r64> dist_r64(0.1, 0.9);
  std::uniform_real_distribution<r32> dist_r32(0.1, 0.9);
  std::uniform_int_distribution<i32> dist_i32(0, n_type);

  for (i = 0; i < n + n + 1; i++) {
    bond_r0[i] = dist_r64(g) + 0.001;
    // select two distinct atoms in the kernel to evaluate their forces
    bonds[i] = { (i+1)%(n+1), 
                 dist_i32(g) };
  }


  for (i = 0; i < n + 1; i++) {
    force_x[i] = force_y[i] = force_z[i] = 0.f;
    nbond[i] = dist_i32(g);
    coord_merged[i] = {dist_r32(g), dist_r32(g), dist_r32(g), 0};
    r32 vx = dist_r32(g), vy = dist_r32(g), vz = dist_r32(g);
    veloc[i] = {vx, vy, vz, sqrtf(vx*vx+vy*vy+vz*vz)};

    bond_l0[i] = dist_r32(g);
    gamt[i] = dist_r32(g);
    gamc[i] = ((dist_i32(g) % 4) + 4) * gamt[i]; // gamt[i] <= 3.0*gamc[i]
    temp[i] = dist_r32(g);
    mu_targ[i] = dist_r32(g);
    qp[i] = dist_r32(g);
    sigc[i] = sqrt(2.0*temp[i]*(3.0*gamc[i]-gamt[i]));
    sigt[i] = 2.0*sqrt(gamt[i]*temp[i]);
  }

  wlcpow_dump(0,repeat,n,padding,period,coord_merged,veloc,nbond,bonds,bond_r0,
    bond_l0,temp,mu_targ,qp,gamc,gamt,sigc,sigt,force_x,force_y,force_z,g,dist_r64,dist_r32,dist_i32);

  {
    const int teams = (n + 127) / 128;
    const int blocks = 128;

    auto start = std::chrono::steady_clock::now();

    // note the outputs are not reset for each run
    for (i = 0; i < repeat; i++) {
      kernel_call (
        force_x,
        force_y,
        force_z,
        coord_merged,
        veloc,
        nbond,
        bonds,
        bond_r0,
        temp,
        bond_l0,
        mu_targ,
        qp,
        gamc,
        gamt,
        sigc,
        sigt,
        period,
        padding,
        n,
        teams,
        blocks);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", time * 1e-3f / repeat);
  }

  wlcpow_dump(1,repeat,n,padding,period,coord_merged,veloc,nbond,bonds,bond_r0,
    bond_l0,temp,mu_targ,qp,gamc,gamt,sigc,sigt,force_x,force_y,force_z,g,dist_r64,dist_r32,dist_i32);

  bool finite=true;
  // no NaN values in the outputs
  for (i = 0; i < n+1; i++) {
    bool r = (isnan(force_x[i]) || isnan(force_y[i]) || isnan(force_z[i]));
    if (r) printf("There are NaN numbers at index %d\n", i);
    if(!std::isfinite(force_x[i])||!std::isfinite(force_y[i])||!std::isfinite(force_z[i]))finite=false;
  }

  double force_x_sum = 0, force_y_sum = 0, force_z_sum = 0;
  for (i = 0; i < n+1; i++) {
    force_x_sum += force_x[i];
    force_y_sum += force_y[i];
    force_z_sum += force_z[i];
  }
  // values are meaningless, but they should be consistent across devices
  printf("checksum: forceX=%lf forceY=%lf forceZ=%lf\n",
    force_x_sum/(n+1), force_y_sum/(n+1), force_z_sum/(n+1));
  
#ifdef DEBUG
  for (i = 0; i < 16; i++) {
    printf("%d %lf %lf %lf\n", i, force_x[i], force_y[i], force_z[i]);
  }
#endif

  if(!finite){fprintf(stderr,"WLCPOW nonfinite force validation failed\n");return 1;}
  return 0;
}catch(const std::exception &e){fprintf(stderr,"WLCPOW error: %s\n",e.what());return 1;}
