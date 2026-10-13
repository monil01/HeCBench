/* Serial translation of attention-paged-cuda.
 * Copyright (c) 2023, The vLLM team.
 * Copyright (c) 2020-2023, NVIDIA CORPORATION. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

static uint16_t bf16_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7fffffffU) > 0x7f800000U) return uint16_t((bits >> 16) | 0x40U);
    bits += 0x7fffU + ((bits >> 16) & 1U); // round to nearest, ties to even
    return uint16_t(bits >> 16);
}
static float bf16_float(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
static float rounded(float value, bool bf16) {
    return bf16 ? bf16_float(bf16_bits(value)) : value;
}
static uint32_t xorshift(uint32_t& state) {
    state ^= state << 13; state ^= state >> 17; state ^= state << 5;
    return state;
}
static float uniform(uint32_t value) { return (value >> 8) * 0x1.0p-24f; }
static float generated(size_t index, float scale) {
    uint32_t state = 1234U ^ uint32_t(index);
    const float u = uniform(xorshift(state));
    return -scale + (scale - (-scale)) * u;
}
static float slope(int index) {
    uint32_t state = 1234U ^ uint32_t(index);
    const float u1 = uniform(xorshift(state));
    const float u2 = uniform(xorshift(state));
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

struct Inputs {
    int seqs, heads, dim, length, blocks, block_size, table_stride, x;
    bool bf16;
    float scale;
    std::vector<float> query, slopes, cache32;
    std::vector<uint16_t> cache16;
    std::vector<int> lengths, tables, page_slot;
    size_t page_size;
};

static Inputs initialize(int seqs, int heads, int dim, int length, int blocks, bool bf16) {
    Inputs a;
    a.seqs = seqs; a.heads = heads; a.dim = dim; a.length = length; a.blocks = blocks;
    a.bf16 = bf16; a.block_size = bf16 ? 32 : 16; a.x = bf16 ? 8 : 4;
    a.table_stride = (length - 1) / a.block_size + 1;
    a.scale = 1.f / std::sqrt(float(dim));
    a.query.resize(size_t(seqs) * heads * dim);
    for (size_t i = 0; i < a.query.size(); ++i) a.query[i] = rounded(generated(i, a.scale), bf16);
    a.slopes.resize(heads);
    for (int h = 0; h < heads; ++h) a.slopes[h] = slope(h);
    a.lengths.resize(seqs);
    a.tables.resize(size_t(seqs) * a.table_stride);
    std::srand(1234);
    for (int& len : a.lengths) len = std::rand() % length + 1;
    for (int& page : a.tables) page = std::rand() % blocks;
    a.page_slot.assign(blocks, -1);
    int count = 0;
    for (int page : a.tables) if (a.page_slot[page] < 0) a.page_slot[page] = count++;
    a.page_size = size_t(heads) * dim * a.block_size;
    if (bf16) a.cache16.resize(size_t(count) * a.page_size);
    else a.cache32.resize(size_t(count) * a.page_size);
    const float cache_scale = std::pow(float(dim), -0.5f);
    // Both CUDA fills use seed=1234 and the same flat index and scale.
    // K/V are the identical raw array, consumed through different layouts.
    for (int page = 0; page < blocks; ++page) {
        if (a.page_slot[page] < 0) continue;
        const size_t dst = size_t(a.page_slot[page]) * a.page_size;
        const size_t src = size_t(page) * a.page_size;
        for (size_t i = 0; i < a.page_size; ++i) {
            const float value = generated(src + i, cache_scale);
            if (bf16) a.cache16[dst+i] = bf16_bits(value);
            else a.cache32[dst+i] = value;
        }
    }
    return a;
}

static float cached(const Inputs& a, size_t p) {
    return a.bf16 ? bf16_float(a.cache16[p]) : a.cache32[p];
}
static size_t head_base(const Inputs& a, int seq, int head, int token) {
    const int page = a.tables[size_t(seq) * a.table_stride + token / a.block_size];
    return size_t(a.page_slot[page]) * a.page_size + size_t(head) * a.dim * a.block_size;
}
static size_t key_offset(const Inputs& a, int d, int t) {
    return size_t(d / a.x) * a.block_size * a.x + (t % a.block_size) * a.x + d % a.x;
}

// Actual v1 kernel: unpartitioned, non-block-sparse, query heads == KV heads.
// Scalar loops replace GPU reduction trees but preserve storage/rounding.
static void attention(const Inputs& a, std::vector<float>& out,
                      std::vector<float>& weights, std::vector<size_t>& bases) {
    for (int s = 0; s < a.seqs; ++s) {
        const int len = a.lengths[s];
        for (int h = 0; h < a.heads; ++h) {
            const size_t qp = (size_t(s) * a.heads + h) * a.dim;
            float maximum = -std::numeric_limits<float>::max();
            for (int t = 0; t < len; ++t) {
                bases[t] = head_base(a, s, h, t);
                float score = 0;
                for (int d = 0; d < a.dim; ++d)
                    score += a.query[qp+d] * cached(a, bases[t] + key_offset(a, d, t));
                score *= a.scale;
                score += a.slopes[h] != 0 ? a.slopes[h] * float(t - len + 1) : 0;
                weights[t] = score;
                maximum = std::fmax(maximum, score);
            }
            float total = 0;
            for (int t = 0; t < len; ++t) {
                weights[t] = std::exp(weights[t] - maximum);
                total += weights[t];
            }
            const float inverse = 1.f / (total + 1e-6f);
            for (int t = 0; t < len; ++t) weights[t] = rounded(weights[t] * inverse, a.bf16);
            for (int d = 0; d < a.dim; ++d) {
                float sum = 0;
                for (int t = 0; t < len; ++t) {
                    const float value = cached(a, bases[t] + size_t(d) * a.block_size + t % a.block_size);
                    // dot(L_vec,V_vec) uses BF16 products before FP32 sum.
                    sum += rounded(weights[t] * value, a.bf16);
                }
                out[qp+d] = rounded(sum, a.bf16);
            }
        }
    }
}

// Source reference.h intentionally retained, including its unpacked key
// indexing and absence of kernel denominator epsilon / BF16 weight products.
static void source_reference(const Inputs& a, std::vector<float>& out) {
    for (int s = 0; s < a.seqs; ++s)
        for (int h = 0; h < a.heads; ++h) {
            const int len = a.lengths[s];
            const size_t qp = (size_t(s) * a.heads + h) * a.dim;
            std::vector<float> logits(len);
            float maximum = -INFINITY;
            for (int t = 0; t < len; ++t) {
                float score = 0;
                const size_t base = head_base(a, s, h, t);
                for (int d = 0; d < a.dim; ++d)
                    score += a.query[qp+d] * cached(a, base + size_t(d) * a.block_size + t % a.block_size);
                score *= a.scale;
                score += a.slopes[h] * float(t - len + 1);
                logits[t] = score;
                maximum = std::max(maximum, score);
            }
            float total = 0;
            for (float& v : logits) { v = std::exp(v - maximum); total += v; }
            for (float& v : logits) v /= total;
            for (int d = 0; d < a.dim; ++d) {
                float sum = 0;
                for (int t = 0; t < len; ++t)
                    sum += logits[t] * cached(a, head_base(a, s, h, t) + size_t(d) * a.block_size + t % a.block_size);
                out[qp+d] = rounded(sum, a.bf16);
            }
        }
}

static void run(int seqs, int heads, int dim, int length, int blocks, int repeat, bool bf16) {
    std::printf("kv cache block size = %d\n", bf16 ? 32 : 16);
    const Inputs a = initialize(seqs, heads, dim, length, blocks, bf16);
    std::vector<float> out(a.query.size(), std::numeric_limits<float>::quiet_NaN()), expected(out.size());
    std::vector<float> weights(length);
    std::vector<size_t> bases(length);
    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) attention(a, out, weights, bases);
    const auto end = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(end - start).count() / repeat;
    std::printf("Average execution time of the kernel: %f (us)\n", us);
    source_reference(a, expected);
    bool ok = true;
    for (size_t i = 0; i < out.size(); ++i) {
        const float difference = std::fabs(rounded(out[i] - expected[i], bf16));
        if (!std::isfinite(out[i]) || !std::isfinite(expected[i]) ||
            difference > 1e-3f + 1e-5f * std::fabs(expected[i])) {
            std::printf("Mismatch at index %zu: %f %f\n", i, out[i], expected[i]);
            ok = false; break;
        }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    std::fflush(stdout);
}

int main(int argc, char** argv) {
    if (argc != 7) {
        std::printf("Usage: %s <batch size> <number of query heads> <head size> <max_seq_len> <number of cache blocks> <repeat>\n", argv[0]);
        std::printf("head size choices [32, 64, 80, 96, 112, 120, 128, 192, 256]\n");
        return 1;
    }
    const int seqs = std::atoi(argv[1]), heads = std::atoi(argv[2]), dim = std::atoi(argv[3]);
    const int length = std::atoi(argv[4]), blocks = std::atoi(argv[5]), repeat = std::atoi(argv[6]);
    bool supported = false;
    for (int value : {32,64,80,96,112,120,128,192,256}) supported |= dim == value;
    if (!supported) { std::printf("Error: unsupported head size: %d\n", dim); return 1; }
    if (seqs <= 0 || heads <= 0 || length <= 0 || blocks <= 0 || repeat <= 0) {
        std::printf("Error: dimensions and repeat must be positive\n"); return 1;
    }
    std::printf("query shape = [%d (num_seqs), %d (num_query_heads), %d (head_size)]\n", seqs, heads, dim);
    std::printf("Number of kv heads = %d\nNumber of kv cache blocks = %d\nmax_seq_len = %d\n", heads, blocks, length);
    try {
        std::printf("\n-------------------\nFP32 PageAttention v1\n--------------------\n");
        run(seqs, heads, dim, length, blocks, repeat, false);
        std::printf("\n-------------------\nBF16 PageAttention v1\n--------------------\n");
        run(seqs, heads, dim, length, blocks, repeat, true);
    } catch (const std::exception& e) { std::fprintf(stderr, "Error: %s\n", e.what()); return 1; }
    return 0; // Source reports verification status in stdout.
}
