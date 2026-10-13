#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace twell {
using BF = uint16_t;
inline float value(BF b) {
    uint32_t u = uint32_t(b) << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}
inline BF bits(float f) {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return BF((u >> 16) | 0x40U);
    return BF((u + 0x7fffU + ((u >> 16) & 1U)) >> 16);
}
inline float round_bf(float f) { return value(bits(f)); }
inline std::vector<BF> fill(size_t n, unsigned seed, float scale, float offset) {
    std::vector<BF> a(n);
    for (size_t i = 0; i < n; ++i) {
        unsigned h = unsigned(i) * 2654435761U ^ seed;
        h ^= h >> 13; h *= 0x5bd1e995U; h ^= h >> 15;
        float u = float(h & 0xffffU) / 65535.0f;
        a[i] = bits((u - 0.5f) * scale + offset);
    }
    return a;
}
struct Weights { std::vector<BF> gate, up, down; };
inline Weights weights(int d, int f, unsigned g, unsigned u, unsigned w, float bias) {
    size_t n = size_t(d) * f;
    return {fill(n, g, .10f, bias), fill(n, u, .10f, 0), fill(n, w, .10f, 0)};
}

// Dense-to-TwELL. CUDA packs positive FP32 gate sums as BF16 and indices.
// Ascending feature order resolves CUDA's unspecified atomic packing order.
// Overflow follows the bounded, lossy SYCL counterpart (validation rejects it).
inline void pack(const BF* a, const BF* g, uint32_t* p, int d, int f) {
    for (int t = 0; t < f / 256; ++t) {
        uint32_t* tile = p + t * 32;
        std::fill(tile, tile + 32, 0U);
        unsigned count = 0;
        for (int c = 0; c < 256; ++c) {
            int j = t * 256 + c;
            float s = 0;
            for (int k = 0; k < d; ++k)
                s += value(a[k]) * value(g[size_t(j) * d + k]);
            if (s > 0) {
                tile[1 + count % 31] = uint32_t(j) | (uint32_t(bits(s)) << 16);
                ++count;
            }
        }
        tile[0] = count;
    }
}

// Serial emulation of the 32 CUDA lane partials and butterfly UP reduction.
inline void unpack_project(const BF* a, const Weights& w, const uint32_t* p,
                           BF* out, int d, int f, bool hp) {
    std::vector<float> acc(d, 0);
    for (int t = 0; t < f / 256; ++t) {
        const uint32_t* tile = p + t * 32;
        unsigned n = std::min(tile[0], 31U);
        for (unsigned slot = 1; slot <= n; ++slot) {
            unsigned j = tile[slot] & 0xffffU;
            float gate = value(BF(tile[slot] >> 16));
            float lanes[32] = {};
            for (int lane = 0; lane < 32; ++lane)
                for (int chunk = 0; chunk < d / 256; ++chunk)
                    for (int e = 0; e < 8; ++e) {
                        int k = chunk * 256 + lane * 8 + e;
                        float x = value(a[k]), u = value(w.up[size_t(j) * d + k]);
                        if (hp) lanes[lane] = std::fma(x, u, lanes[lane]);
                        else lanes[lane] += round_bf(x * u);
                    }
            for (int stride = 16; stride; stride /= 2) {
                float old[32]; std::copy(lanes, lanes + 32, old);
                for (int lane = 0; lane < 32; ++lane)
                    lanes[lane] = old[lane] + old[lane ^ stride];
            }
            float feature = hp ? gate * lanes[0] : round_bf(gate * round_bf(lanes[0]));
            for (int k = 0; k < d; ++k) {
                float down = value(w.down[size_t(j) * d + k]);
                if (hp) acc[k] = std::fma(feature, down, acc[k]);
                else acc[k] += round_bf(feature * down);
            }
        }
    }
    for (int k = 0; k < d; ++k) out[k] = bits(acc[k]);
}
inline void layer(const std::vector<BF>& a, const Weights& w,
                  std::vector<uint32_t>& packed, std::vector<BF>& out,
                  size_t m, int d, int f, bool hp) {
    // Reuse only the immediately preceding, byte-identical input in this call.
    // Byte comparison distinguishes signed zeros and BF16 NaN payloads.
    for (size_t row = 0; row < m; ++row) {
        if (row && std::memcmp(a.data() + row * d, a.data() + (row - 1) * d,
                               size_t(d) * sizeof(BF)) == 0)
            std::copy_n(packed.data() + (row - 1) * (f / 8), f / 8,
                        packed.data() + row * (f / 8));
        else
            pack(a.data() + row * d, w.gate.data(), packed.data() + row * (f / 8), d, f);
    }
    for (size_t row = 0; row < m; ++row) {
        // In-place output can change the preceding input; retain its old path.
        if (row && a.data() != out.data() &&
            std::memcmp(a.data() + row * d, a.data() + (row - 1) * d,
                        size_t(d) * sizeof(BF)) == 0)
            std::copy_n(out.data() + (row - 1) * d, d, out.data() + row * d);
        else
            unpack_project(a.data() + row * d, w, packed.data() + row * (f / 8),
                           out.data() + row * d, d, f, hp);
    }
}

// Independent dense reference: both full NT projections, fusion, then full NN
// down projection. No packing, sparse traversal, or lane reduction is shared.
inline void dense_reference(const std::vector<BF>& a, const Weights& w,
                            std::vector<BF>& out, std::vector<int>& counts,
                            size_t m, int d, int f) {
    std::vector<float> gate(f), up(f), h(f);
    counts.assign(m * (f / 256), 0);
    for (size_t row = 0; row < m; ++row) {
        if (row && a.data() != out.data() &&
            std::memcmp(a.data() + row * d, a.data() + (row - 1) * d,
                        size_t(d) * sizeof(BF)) == 0) {
            std::copy_n(out.data() + (row - 1) * d, d, out.data() + row * d);
            std::copy_n(counts.data() + (row - 1) * (f / 256), f / 256,
                        counts.data() + row * (f / 256));
            continue;
        }
        for (int j = 0; j < f; ++j) {
            float g = 0, u = 0;
            for (int k = 0; k < d; ++k) {
                float x = value(a[row * d + k]);
                g += x * value(w.gate[size_t(j) * d + k]);
                u += x * value(w.up[size_t(j) * d + k]);
            }
            gate[j] = g; up[j] = u;
        }
        for (int j = 0; j < f; ++j) {
            bool active = gate[j] > 0;
            counts[row * (f / 256) + j / 256] += active;
            h[j] = (active ? round_bf(gate[j]) : 0) * up[j];
        }
        for (int k = 0; k < d; ++k) {
            float s = 0;
            for (int j = 0; j < f; ++j)
                s = std::fma(h[j], value(w.down[size_t(j) * d + k]), s);
            out[row * d + k] = bits(s);
        }
    }
}
} // namespace twell
