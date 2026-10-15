/*
 * GPU-accelerated AIDW interpolation algorithm
 *
 * Implemented with / without CUDA Shared Memory
 *
 * By Dr.Gang Mei
 *
 * Created on 2015.11.06, China University of Geosciences,
 *                        gang.mei@cugb.edu.cn
 * Revised on 2015.12.14, China University of Geosciences,
 *                        gang.mei@cugb.edu.cn
 *
 * Related publications:
 *  1) "Evaluating the Power of GPU Acceleration for IDW Interpolation Algorithm"
 *     http://www.hindawi.com/journals/tswj/2014/171574/
 *  2) "Accelerating Adaptive IDW Interpolation Algorithm on a Single GPU"
 *     http://arxiv.org/abs/1511.02186
 *
 * License: http://creativecommons.org/licenses/by/4.0/
 */

#include <cmath>
#include "aidw.h"
void AIDW_Kernel(
    const float *__restrict dx,
    const float *__restrict dy,
    const float *__restrict dz,
    const int dnum,
    const float *__restrict ix,
    const float *__restrict iy,
          float *__restrict iz,
    const int inum,
    const float area,
    const float *__restrict avg_dist, Trace *trace)

{
  for (int tid = 0; tid < inum; tid++) {
    float sum = 0.f, dist = 0.f, t = 0.f, z = 0.f, alpha = 0.f;

    float r_obs = avg_dist[tid];                // The observed average nearest neighbor distance
    float r_exp = 1.f / (2.f * sqrtf(dnum / area)); // The expected nearest neighbor distance for a random pattern
    float R_S0 = r_obs / r_exp;                 // The nearest neighbor statistic

    // Normalize the R(S0) measure such that it is bounded by 0 and 1 by a fuzzy membership function
    float u_R = 0.f;
    if(R_S0 >= R_min) u_R = 0.5f-0.5f * cosf(3.1415926f / R_max * (R_S0 - R_min));
    if(R_S0 >= R_max) u_R = 1.f;

    // Determine the appropriate distance-decay parameter alpha by a triangular membership function
    // Adaptive power parameter: a (alpha)
    if(u_R>= 0.f && u_R<=0.1f)  alpha = a1;
    if(u_R>0.1f && u_R<=0.3f)  alpha = a1*(1.f-5.f*(u_R-0.1f)) + a2*5.f*(u_R-0.1f);
    if(u_R>0.3f && u_R<=0.5f)  alpha = a3*5.f*(u_R-0.3f) + a1*(1.f-5.f*(u_R-0.3f));
    if(u_R>0.5f && u_R<=0.7f)  alpha = a3*(1.f-5.f*(u_R-0.5f)) + a4*5.f*(u_R-0.5f);
    if(u_R>0.7f && u_R<=0.9f)  alpha = a5*5.f*(u_R-0.7f) + a4*(1.f-5.f*(u_R-0.7f));
    if(u_R>0.9f && u_R<=1.f)  alpha = a5;
    alpha *= 0.5f; // Half of the power

    // Weighted average
    for(int j = 0; j < dnum; j++) {
      dist = (ix[tid] - dx[j]) * (ix[tid] - dx[j]) + (iy[tid] - dy[j]) * (iy[tid] - dy[j]) ;
      t = 1.f /( powf(dist, alpha));  sum += t;  z += dz[j] * t;
    }
    iz[tid] = z / sum;
    if (trace) trace[tid] = {r_obs,r_exp,R_S0,u_R,alpha,sum,z};
  }
}


// Literal shared-tile stages: all loaders publish, all consumers accumulate,
// then every consumer finishes before the tile is overwritten.
void AIDW_Kernel_Tiled(const float *__restrict dx, const float *__restrict dy,
    const float *__restrict dz, int dnum, const float *__restrict ix,
    const float *__restrict iy, float *__restrict iz, int inum, float area,
    const float *__restrict avg_dist, Trace *trace)
{
  for (int team = 0; team < (inum + BLOCK_SIZE - 1) / BLOCK_SIZE; ++team) {
    float sdx[BLOCK_SIZE], sdy[BLOCK_SIZE], sdz[BLOCK_SIZE];
    float powers[BLOCK_SIZE], sum_up[BLOCK_SIZE] = {}, sum_dn[BLOCK_SIZE] = {};
    int active = inum - team * BLOCK_SIZE;
    if (active > BLOCK_SIZE) active = BLOCK_SIZE;
    for (int lid = 0; lid < active; ++lid) {
      int tid = team * BLOCK_SIZE + lid;
      float alpha = 0.f;
    float r_obs = avg_dist[tid];                // The observed average nearest neighbor distance
    float r_exp = 1.f / (2.f * sqrtf(dnum / area)); // The expected nearest neighbor distance for a random pattern
    float R_S0 = r_obs / r_exp;                 // The nearest neighbor statistic

    // Normalize the R(S0) measure such that it is bounded by 0 and 1 by a fuzzy membership function
    float u_R = 0.f;
    if(R_S0 >= R_min) u_R = 0.5f-0.5f * cosf(3.1415926f / R_max * (R_S0 - R_min));
    if(R_S0 >= R_max) u_R = 1.f;

    // Determine the appropriate distance-decay parameter alpha by a triangular membership function
    // Adaptive power parameter: a (alpha)
    if(u_R>= 0.f && u_R<=0.1f)  alpha = a1;
    if(u_R>0.1f && u_R<=0.3f)  alpha = a1*(1.f-5.f*(u_R-0.1f)) + a2*5.f*(u_R-0.1f);
    if(u_R>0.3f && u_R<=0.5f)  alpha = a3*5.f*(u_R-0.3f) + a1*(1.f-5.f*(u_R-0.3f));
    if(u_R>0.5f && u_R<=0.7f)  alpha = a3*(1.f-5.f*(u_R-0.5f)) + a4*5.f*(u_R-0.5f);
    if(u_R>0.7f && u_R<=0.9f)  alpha = a5*5.f*(u_R-0.7f) + a4*(1.f-5.f*(u_R-0.7f));
    if(u_R>0.9f && u_R<=1.f)  alpha = a5;
    alpha *= 0.5f; // Half of the power


      powers[lid] = alpha;
      if (trace) trace[tid] = {r_obs,r_exp,R_S0,u_R,alpha,0.f,0.f};
    }
    int part = (dnum - 1) / BLOCK_SIZE;
    for (int m = 0; m <= part; ++m) {
      int num_threads = dnum - BLOCK_SIZE * m;
      if (num_threads > BLOCK_SIZE) num_threads = BLOCK_SIZE;
      for (int lid = 0; lid < num_threads; ++lid) {
        sdx[lid] = dx[lid + BLOCK_SIZE * m];
        sdy[lid] = dy[lid + BLOCK_SIZE * m];
        sdz[lid] = dz[lid + BLOCK_SIZE * m];
      }
      // Load barrier. Full CLI tiles use exactly the source 256 entries.
      // For non-CLI fixtures, do not consume undefined final-tile entries.
      for (int lid = 0; lid < active; ++lid) {
        int tid = team * BLOCK_SIZE + lid;
        float six_t = ix[tid], siy_t = iy[tid];
        float alpha = powers[lid];
        for (int e = 0; e < num_threads; ++e) {
          float six_s = six_t - sdx[e];
          float siy_s = siy_t - sdy[e];
          float dist = six_s * six_s + siy_s * siy_s;
          float t = 1.f / powf(dist, alpha);
          sum_dn[lid] += t;
          sum_up[lid] += t * sdz[e];
        }
      }
      // Consumer barrier: next m may now overwrite shared storage.
    }
    for (int lid = 0; lid < active; ++lid) {
      int tid = team * BLOCK_SIZE + lid;
      iz[tid] = sum_up[lid] / sum_dn[lid];
      if (trace) {
        trace[tid].sum = sum_dn[lid];
        trace[tid].weighted = sum_up[lid];
      }
    }
  }
}
