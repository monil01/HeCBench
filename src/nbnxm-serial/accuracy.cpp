#include "kernel.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

// Separate double direct-pair oracle, using analytic erf/exponential Ewald force,
// not the kernel's rational polynomial, thread buffers, shuffles or reduction tree.
static void direct_reference(const Data& d, bool shift, std::vector<double>& force,
                             std::vector<double>& shift_force) {
    const double sqrt_pi = std::sqrt(std::acos(-1.0));
    for (int b = 0; b < d.blocks; ++b) {
        const Sci s = d.sci[b];
        for (int j4 = s.start; j4 < s.end; ++j4) for (int jm = 0; jm < 4; ++jm)
            for (int ic = 0; ic < 8; ++ic) for (int ix = 0; ix < 8; ++ix) for (int jx = 0; jx < 8; ++jx) {
                const int ci = s.sci*8+ic, cj = d.cj4[j4].cj[jm];
                const Mask m = d.cj4[j4].imei[jx/4];
                const uint32_t bit = 1u<<(jm*8+ic);
                if (!(m.imask&bit)) continue;
                if (s.shift == central_shift && ci == cj && jx <= ix) continue;
                const int ai = ci*8+ix, aj = cj*8+jx;
                const V4 i = d.xq[ai], j = d.xq[aj];
                const double delta[] = {static_cast<double>(i.x)+d.shift[s.shift].v[0]-j.x,
                                        static_cast<double>(i.y)+d.shift[s.shift].v[1]-j.y,
                                        static_cast<double>(i.z)+d.shift[s.shift].v[2]-j.z};
                double r2 = delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2];
                if (!(r2 < d.cutoff2)) continue;
                r2 = std::max(r2,static_cast<double>(min_distance2));
                const double r = std::sqrt(r2), inverse = 1/r, inverse2 = 1/r2;
                const bool include = d.excl[m.excl].pair[(jx%4)*8+ix]&bit;
                const V2 coeff = d.nbfp[d.num_types*d.types[ai]+d.types[aj]];
                const double inv6 = include ? inverse2*inverse2*inverse2 : 0;
                const double z = d.beta*r;
                const double correction = 2*d.beta*std::exp(-z*z)/(sqrt_pi*r2)-std::erf(z)/(r2*r);
                const double factor = inv6*(coeff.y*inv6-coeff.x)*inverse2+
                    static_cast<double>(i.q)*d.eps*j.q*((include ? inverse2*inverse : 0)+correction);
                for (int k = 0; k < 3; ++k) {
                    const double f = delta[k]*factor;
                    force[ai*3+k] += f; force[aj*3+k] -= f;
                    if (shift && s.shift != central_shift) shift_force[s.shift*3+k] += f;
                }
            }
    }
}
static bool close(float value, double expected) {
    return std::isfinite(value) && std::abs(value-expected) <= 1e-3*std::max(1.0,std::abs(expected));
}
static bool check(Data d, bool shift, int repeats = 1) {
    std::vector<double> expected(d.force.size()*3), shifted(d.shift_force.size()*3);
    for (size_t i = 0; i < d.force.size(); ++i) for (int k = 0; k < 3; ++k) expected[i*3+k] = d.force[i].v[k];
    for (size_t i = 0; i < d.shift_force.size(); ++i) for (int k = 0; k < 3; ++k) shifted[i*3+k] = d.shift_force[i].v[k];
    for (int r = 0; r < repeats; ++r) { direct_reference(d,shift,expected,shifted); kernel(d,shift); }
    for (size_t i = 0; i < d.force.size(); ++i) for (int k = 0; k < 3; ++k)
        if (!close(d.force[i].v[k],expected[i*3+k])) {
            std::printf("FAIL: atom%zu component%d actual=%g ref=%g\n",i,k,d.force[i].v[k],expected[i*3+k]); return false;
        }
    for (size_t i = 0; i < d.shift_force.size(); ++i) for (int k = 0; k < 3; ++k)
        if (!close(d.shift_force[i].v[k],shifted[i*3+k])) return false;
    return true;
}
static Data fixture() {
    Data d;
    d.blocks = 1; d.num_types = 2; d.beta = 1.3f; d.eps = 1.2f;
    d.xq.resize(128); d.force.assign(128,{{0,0,0}});
    d.shift.assign(45,{{0,0,0}}); d.shift_force.assign(45,{{0,0,0}});
    d.types.resize(128); d.nbfp = {{1e-5f,1e-7f},{2e-5f,2e-7f},{3e-5f,3e-7f},{4e-5f,4e-7f}};
    for (int a = 0; a < 128; ++a) {
        d.types[a] = a%2;
        if (a < 64) d.xq[a] = {0.03f*(a%8),0.04f*((a/8)%4),0.02f*(a/32),0.01f*(a%5-2)};
        else d.xq[a] = {0.6f+0.025f*(a%8),0.2f+0.03f*((a/8)%4),0.1f+0.01f*(a%5),0.01f*(a%7-3)};
    }
    d.sci = {{0,0,0,1}};
    d.cj4.resize(1);
    for (int jm = 0; jm < 4; ++jm) d.cj4[0].cj[jm] = 8+jm;
    d.cj4[0].imei[0] = {0xffffffffu,0};
    d.cj4[0].imei[1] = {0x55555555u,1};
    d.excl.resize(2);
    for (int i = 0; i < 32; ++i) { d.excl[0].pair[i] = 0xaaaaaaaau; d.excl[1].pair[i] = i%2 ? 0xffffffffu : 0u; }
    return d;
}
static double potential(double r, double c6, double c12, double q, double beta, bool include) {
    return (include ? c12/(12*std::pow(r,12))-c6/(6*std::pow(r,6))+q/r : 0)-q*std::erf(beta*r)/r;
}
int main() {
    int cases = 0;
    for (double z : {0.0,0.01,0.1,0.5,1.0,2.0,3.0}) {
        const double expected = z == 0 ? -4/(3*std::sqrt(std::acos(-1.0))) :
            2*std::exp(-z*z)/(std::sqrt(std::acos(-1.0))*z*z)-std::erf(z)/(z*z*z);
        if (!close(pme_correction(static_cast<float>(z*z)),expected)) return 1;
        ++cases;
    }
    for (int scenario = 0; scenario < 7; ++scenario) for (bool shift : {false,true}) {
        Data d = fixture();
        if (scenario == 0) { d.cj4[0].imei[0].imask = 0; d.cj4[0].imei[1].imask = 0; }
        if (scenario == 1) d.shift[0] = {{0.125f,0.0625f,-0.03125f}};
        if (scenario == 2) {
            d.sci[0].shift = central_shift;
            for (int j = 0; j < 4; ++j) d.cj4[0].cj[j] = j;
            // Coulomb-only central self fixture avoids ill-conditioned sums of
            // enormous r^-14 LJ terms; isolated LJ derivatives are checked below.
            d.nbfp.assign(4,{0,0});
        }
        if (scenario == 3) d.cutoff2 = 0.3f;
        if (scenario == 4) for (Excl& e : d.excl) for (uint32_t& p : e.pair) p = 0;
        if (scenario == 5) { d.cj4[0].imei[0].imask = 0x80000000u; d.cj4[0].imei[1].imask = 0x1u; }
        if (scenario == 6) { d.sci.push_back({0,1,0,1}); d.blocks = 2; d.shift[1] = {{-0.0625f,0,0}}; }
        if (!check(d,shift,2)) return 1;
        ++cases;
    }
    // Retained dense central LJ cancellation regression, both shift modes.
    // This previously failed with FP32 intermediates; keep the same input and
    // unchanged analytic bound instead of substituting Coulomb-only data.
    for (bool shift : {false,true}) {
        Data d = fixture();
        d.sci[0].shift = central_shift;
        for (int j = 0; j < 4; ++j) d.cj4[0].cj[j] = j;
        if (!check(d,shift)) return 1;
        ++cases;
    }
    // Named two-atom analytical/finite-difference fixture. Type-specific LJ
    // coefficients isolate one selected pair without omitting kernel stages.
    for (int mode = 0; mode < 4; ++mode) {
        Data d = fixture();
        d.num_types = 3; d.nbfp.assign(9,{0,0});
        std::fill(d.types.begin(),d.types.end(),0);
        for (V4& x : d.xq) x.q = 0;
        d.types[0] = 1; d.types[64] = 2;
        d.xq[0] = {0,0,0,mode ? 0.4f : 0.f};
        d.xq[64] = {0.8f,0,0,mode ? -0.3f : 0.f};
        d.cj4[0].imei[0] = {1u,0}; d.cj4[0].imei[1] = {0u,0};
        for (uint32_t& p : d.excl[0].pair) p = mode == 2 ? 0u : 1u;
        if (mode == 0 || mode == 3) d.nbfp[5] = {0.5f,0.25f};
        if (!check(d,true)) return 1;
        Data actual = d; kernel(actual,true);
        const double r = d.xq[64].x, h = 1e-5;
        const double q = static_cast<double>(d.xq[0].q)*d.eps*d.xq[64].q;
        const bool included = mode != 2;
        const double gradient = -(potential(r+h,d.nbfp[5].x,d.nbfp[5].y,q,d.beta,included)-
                                  potential(r-h,d.nbfp[5].x,d.nbfp[5].y,q,d.beta,included))/(2*h);
        if (!close(actual.force[0].v[0],-gradient) ||
            !close(actual.force[64].v[0],gradient)) return 1;
        ++cases;
    }
    // Clamp and strict-cutoff fixtures with LJ disabled, finite Coulomb forces.
    for (float distance : {1e-5f,1.f,1.25f}) {
        Data d = fixture(); d.num_types = 1; d.nbfp.assign(1,{0,0});
        std::fill(d.types.begin(),d.types.end(),0);
        for (V4& x : d.xq) x.q = 0;
        d.xq[0] = {0,0,0,0.1f}; d.xq[64] = {distance,0,0,0.1f};
        d.cj4[0].imei[0] = {1,0}; d.cj4[0].imei[1] = {0,0};
        for (uint32_t& p : d.excl[0].pair) p = 1;
        if (!check(d,true)) return 1;
        ++cases;
    }
    std::printf("PASS: %d analytic/direct-pair/finite-difference cases; PME, LJ, exclusions, masks, central self, cutoff/clamp, shifts and both force reductions\n",cases);
    return 0;
}
