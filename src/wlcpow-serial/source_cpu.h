#pragma once
#include "utils.h"
void source_bond_wlcpowallvisc(
             r64*  force_x,
             r64*  force_y,
             r64*  force_z,
    const float4*  coord_merged,
    const float4*  veloc,
    const int*   nbond,
    const int2*  bonds,
    const r64*  bond_r0,
    const r32*  temp_global,
    const r32*  r0_global,
    const r32*  mu_targ_global,
    const r32*  qp_global,
    const r32*  gamc_global,
    const r32*  gamt_global,
    const r32*  sigc_global,
    const r32*  sigt_global,
    const float3 period,
    const int padding,
    const int n_local,
    const int teams,
    const int blocks );
