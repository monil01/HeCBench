// Modified serial driver for nbnxm-cuda; original attribution in COPYRIGHT.
#include "kernel.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

void initialize_standard(Data& d) {
    d.blocks = 3199; d.num_types = 32;
    d.cutoff2 = 1.f; d.beta = 3.12341f; d.eps = 138.935f;
    d.xq.assign(num_atoms,{1.f,0.5f,0.25f,0.125f});
    d.force.assign(num_atoms,{{1.f,0.5f,0.25f}});
    d.shift.assign(45,{{1.f,0.5f,0.25f}});
    d.shift_force.assign(45,{{1.f,0.5f,0.25f}});
    d.cj4.resize(56881); d.sci.resize(4806); d.excl.resize(19205);
    d.types.resize(num_atoms); d.nbfp.assign(1024,{0.5f,0.25f});
    for (int i = 0; i < 56881; ++i) {
        for (int j = 0; j < 4; ++j) d.cj4[i].cj[j] = i+j;
        for (int w = 0; w < 2; ++w) d.cj4[i].imei[w] = {0u,0};
    }
    for (int i = 0; i < 4806; ++i) d.sci[i] = {i,0,8*i,8*i+7};
    for (Excl& e : d.excl) for (uint32_t& bit : e.pair) bit = 7u;
    for (int i = 0; i < num_atoms; ++i) d.types[i] = i%2;
}
bool verify_standard(const Data& d) {
    // Analytical invariant for the source's all-zero masks; every output checked.
    for (const V3& f : d.force) if (f.v[0] != 1.f || f.v[1] != 0.5f || f.v[2] != 0.25f) return false;
    for (const V3& f : d.shift_force) if (f.v[0] != 1.f || f.v[1] != 0.5f || f.v[2] != 0.25f) return false;
    return true;
}
static void checksums(const Data& d) {
#ifdef DEBUG
    float sums[3] = {};
    for (const V3& f : d.force) for (int k = 0; k < 3; ++k) sums[k] += f.v[k];
    std::printf("Checksum (a_f): %f %f %f\n",sums[0],sums[1],sums[2]);
    sums[0] = sums[1] = sums[2] = 0.f;
    for (const V3& f : d.shift_force) for (int k = 0; k < 3; ++k) sums[k] += f.v[k];
    std::printf("Checksum (fShift): %f %f %f\n",sums[0],sums[1],sums[2]);
#else
    (void)d;
#endif
}
int main(int argc, char** argv) {
    if (argc != 2) { std::printf("Usage: %s <repeat>\n",argv[0]); return 1; }
    try {
        char* end = nullptr; errno = 0;
        const long parsed = std::strtol(argv[1],&end,10);
        if (errno || end == argv[1] || *end || parsed <= 0 || parsed > INT_MAX)
            throw std::runtime_error("repeat must be a positive integer");
        const int repeat = static_cast<int>(parsed);
        Data d;
        initialize_standard(d);
        kernel(d,false); // Source warm-up only for the no-shift phase.
        for (int phase = 0; phase < 2; ++phase) {
            if (phase) initialize_standard(d); // Reset all original inputs/outputs.
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < repeat; ++r) kernel(d,phase != 0);
            const auto stop = std::chrono::steady_clock::now();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
            std::printf("Average kernel execution time (%s shift): %f (us)\n",phase ? "w/" : "w/o",(ns*1e-3f)/repeat);
            std::fflush(stdout);
            if (!verify_standard(d)) throw std::runtime_error("Original-mask analytical invariant failed");
            checksums(d);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"nbnxm: %s\n",e.what()); return 1;
    }
}
