// Modified serial translation of nbnxm-cuda (GROMACS LGPL-2.1-or-later).
// Original attribution is retained in COPYRIGHT.
#include "kernel.h"
#include <algorithm>
#include <cmath>

float pme_correction(float z2) {
    const float z4 = z2*z2;
    float d0 = std::fma(0.0011193462567257629232f,z4,0.11583842382862377919f);
    const float d1 = std::fma(0.014866955030185295499f,z4,0.50736591960530292870f);
    d0 = std::fma(d0,z4,1.f);
    d0 = std::fma(d1,z2,d0);
    d0 = 1.f/d0;
    float n0 = std::fma(-1.7357322914161492954e-8f,z4,-0.000053401640219807709149f);
    float n1 = std::fma(1.4703624142580877519e-6f,z4,0.0010054721316683106153f);
    n0 = std::fma(n0,z4,-0.019278317264888380590f);
    n1 = std::fma(n1,z4,0.069670166153766424023f);
    n0 = std::fma(n0,z4,-0.75225204789749321333f);
    n0 = std::fma(n1,z2,n0);
    return n0*d0;
}

static float reduce_j(const V3 row[8], int component) {
    // Exact grouping of the source down/up shuffle lane selections.
    if (component == 0)
        return ((row[0].v[0]+row[1].v[0])+(row[2].v[0]+row[3].v[0]))+
               ((row[4].v[0]+row[5].v[0])+(row[6].v[0]+row[7].v[0]));
    if (component == 1)
        return ((row[1].v[1]+row[0].v[1])+(row[3].v[1]+row[2].v[1]))+
               ((row[5].v[1]+row[4].v[1])+(row[7].v[1]+row[6].v[1]));
    return ((row[2].v[2]+row[3].v[2])+(row[0].v[2]+row[1].v[2]))+
           ((row[6].v[2]+row[7].v[2])+(row[4].v[2]+row[5].v[2]));
}

void kernel(Data& d, bool calc_shift) {
    const float beta2 = d.beta*d.beta, beta3 = d.beta*d.beta*d.beta;
    for (int block = 0; block < d.blocks; ++block) {
        const Sci s = d.sci[block];
        V4 shifted[8][8];
        int i_type[8][8];
        // One register buffer for every logical (tidxj,tidxi,i-cluster) lane.
        V3 fi[8][8][8] = {};
        V3 shift_sum[8] = {};
        for (int ic = 0; ic < 8; ++ic) for (int tx = 0; tx < 8; ++tx) {
            const int ai = (s.sci*8+ic)*8+tx;
            V4 v = d.xq[ai];
            v.x += d.shift[s.shift].v[0];
            v.y += d.shift[s.shift].v[1];
            v.z += d.shift[s.shift].v[2];
            v.q *= d.eps;
            shifted[ic][tx] = v;
            i_type[ic][tx] = d.types[ai];
        }
        for (int j4 = s.start; j4 < s.end; ++j4) {
            const Cj4& group = d.cj4[j4];
            for (int jm = 0; jm < 4; ++jm) {
                for (int ty = 0; ty < 8; ++ty) {
                    const Mask mask = group.imei[ty/4];
                    if (!(mask.imask & (0xffu<<(jm*8)))) continue;
                    const int cj = group.cj[jm], aj = cj*8+ty;
                    const V4 j = d.xq[aj];
                    V3 fj[8] = {};
                    for (int tx = 0; tx < 8; ++tx) {
                        const uint32_t exclusion = d.excl[mask.excl].pair[(ty%4)*8+tx];
                        const bool nonself = !(s.shift == central_shift && ty <= tx);
                        for (int ic = 0; ic < 8; ++ic) {
                            const uint32_t bit = 1u<<(jm*8+ic);
                            if (!(mask.imask & bit)) continue;
                            const int ci = s.sci*8+ic;
                            const V4 i = shifted[ic][tx];
                            const float dx = i.x-j.x, dy = i.y-j.y, dz = i.z-j.z;
                            float r2 = std::fma(dz,dz,std::fma(dy,dy,dx*dx));
                            if (!(r2 < d.cutoff2) || !(nonself || ci != cj)) continue;
                            const float included = exclusion & bit ? 1.f : 0.f;
                            const V2 coeff = d.nbfp[d.num_types*i_type[ic][tx]+d.types[aj]];
                            r2 = std::max(r2,min_distance2);
                            // Evaluate r^-1/2 in double, round once to float; avoids
                            // the extra float sqrt rounding of 1.f/sqrtf(r2).
                            const float inv = static_cast<float>(1.0/std::sqrt(static_cast<double>(r2)));
                            const float inv2 = inv*inv;
                            float inv6 = inv2*inv2*inv2;
                            inv6 *= included;
                            float magnitude = inv6*std::fma(coeff.y,inv6,-coeff.x)*inv2;
                            const float coulomb = std::fma(pme_correction(beta2*r2),beta3,included*inv2*inv);
                            magnitude = std::fma(i.q*j.q,coulomb,magnitude);
                            const float force[3] = {dx*magnitude,dy*magnitude,dz*magnitude};
                            for (int k = 0; k < 3; ++k) {
                                fj[tx].v[k] -= force[k];
                                fi[ty][tx][ic].v[k] += force[k];
                            }
                        }
                    }
                    for (int k = 0; k < 3; ++k) d.force[aj].v[k] += reduce_j(fj,k);
                }
            }
        }
        // Source shared-memory I reduction: offsets4,2,1 in j lanes.
        // Execute this stage even for all-zero interaction masks.
        for (int ic = 0; ic < 8; ++ic) for (int tx = 0; tx < 8; ++tx) {
            const int ai = (s.sci*8+ic)*8+tx;
            for (int k = 0; k < 3; ++k) {
                const float a = (fi[0][tx][ic].v[k]+fi[4][tx][ic].v[k])+
                                (fi[2][tx][ic].v[k]+fi[6][tx][ic].v[k]);
                const float b = (fi[1][tx][ic].v[k]+fi[5][tx][ic].v[k])+
                                (fi[3][tx][ic].v[k]+fi[7][tx][ic].v[k]);
                const float f = a+b;
                d.force[ai].v[k] += f;
                if (calc_shift && s.shift != central_shift) shift_sum[tx].v[k] += f;
            }
        }
        if (calc_shift && s.shift != central_shift)
            for (int tx = 0; tx < 8; ++tx) for (int k = 0; k < 3; ++k)
                d.shift_force[s.shift].v[k] += shift_sum[tx].v[k];
    }
}
