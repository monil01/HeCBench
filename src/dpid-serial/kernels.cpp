// Copyright (c) 2016 Nicolas Weber and Sandra C. Amend / GCC / TU-Darmstadt.
// All rights reserved. BSD 3-Clause license; see LICENSE.
#include "shared.h"
#include <cmath>
#include <cstddef>
#include <stdexcept>

struct Color { float x, y, z, w; };
struct Patch {
    float sx, ex, sy, ey;
    std::uint32_t left, right, top, bottom;
};

static Patch patch(const Params &p, std::uint32_t x, std::uint32_t y)
{
    Patch box;
    box.sx = std::fmax(x * p.pWidth, 0.f);
    box.ex = std::fmin((x + 1) * p.pWidth, float(p.iWidth));
    box.sy = std::fmax(y * p.pHeight, 0.f);
    box.ey = std::fmin((y + 1) * p.pHeight, float(p.iHeight));
    box.left = std::floor(box.sx); box.right = std::ceil(box.ex);
    box.top = std::floor(box.sy); box.bottom = std::ceil(box.ey);
    return box;
}

static float contribution(const Patch &p, float weight, std::uint32_t x, std::uint32_t y)
{
    if (x < p.sx) weight *= 1.f - (p.sx - x);
    if (x + 1.f > p.ex) weight *= 1.f - (x + 1.f - p.ex);
    if (y < p.sy) weight *= 1.f - (p.sy - y);
    if (y + 1.f > p.ey) weight *= 1.f - (y + 1.f - p.ey);
    return weight;
}

static void add(Color &sum, const Pixel &pixel, float weight)
{
    sum.x += pixel.x * weight; sum.y += pixel.y * weight;
    sum.z += pixel.z * weight; sum.w += weight;
}

static void reduce(Color *lanes)
{
    // Lane zero has the same tree as CUDA's shfl_down offsets 16,8,4,2,1.
    for (int offset = 16; offset; offset /= 2)
        for (int lane = 0; lane < offset; ++lane) {
            lanes[lane].x += lanes[lane + offset].x;
            lanes[lane].y += lanes[lane + offset].y;
            lanes[lane].z += lanes[lane + offset].z;
            lanes[lane].w += lanes[lane + offset].w;
        }
}

static void normalize(Color &color)
{
    if (!(color.w > 0.f) || !std::isfinite(color.w))
        throw std::runtime_error("invalid/nonfinite normalization weight");
    color.x /= color.w; color.y /= color.w; color.z /= color.w; color.w = 1.f;
}

static Pixel quantize(const Color &color)
{
    if (!std::isfinite(color.x) || !std::isfinite(color.y) || !std::isfinite(color.z) ||
        color.x < 0.f || color.x >= 256.f || color.y < 0.f || color.y >= 256.f ||
        color.z < 0.f || color.z >= 256.f)
        throw std::runtime_error("invalid/nonfinite RGB output");
    return {static_cast<unsigned char>(color.x), static_cast<unsigned char>(color.y),
            static_cast<unsigned char>(color.z)};
}

static Color filtered_guide(const Params &p, const Pixel *guide, std::uint32_t x, std::uint32_t y)
{
    Color sum = {0.f, 0.f, 0.f, 0.f};
    // Exactly the source TOP/LEFT/CENTER/RIGHT/BOTTOM neighbor order and weights.
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            const long long nx = static_cast<long long>(x) + dx, ny = static_cast<long long>(y) + dy;
            if (nx >= 0 && nx < p.oWidth && ny >= 0 && ny < p.oHeight)
                add(sum, guide[std::size_t(ny) * p.oWidth + nx], (dx == 0 ? 2.f : 1.f) * (dy == 0 ? 2.f : 1.f));
        }
    normalize(sum);
    return sum;
}

void downsample(const Params &p, const Pixel *input, Pixel *guidance, Pixel *output)
{
    // Full guidance pass, with independent float partial sums for all 32 lanes.
    for (std::uint32_t y = 0; y < p.oHeight; ++y)
        for (std::uint32_t x = 0; x < p.oWidth; ++x) {
            const Patch box = patch(p, x, y);
            const std::uint32_t columns = box.right - box.left;
            const std::uint64_t count = std::uint64_t(columns) * (box.bottom - box.top);
            Color lanes[32] = {};
            for (unsigned lane = 0; lane < 32; ++lane)
                for (std::uint64_t i = lane; i < count; i += 32) {
                    const std::uint32_t sx = box.left + i % columns, sy = box.top + i / columns;
                    add(lanes[lane], input[std::size_t(sy) * p.iWidth + sx], contribution(box, 1.f, sx, sy));
                }
            reduce(lanes);
            normalize(lanes[0]);
            guidance[std::size_t(y) * p.oWidth + x] = quantize(lanes[0]);
        }
    // Full distance/lambda/fractional-area reweighted downsampling pass.
    for (std::uint32_t y = 0; y < p.oHeight; ++y)
        for (std::uint32_t x = 0; x < p.oWidth; ++x) {
            const Patch box = patch(p, x, y);
            const Color average = filtered_guide(p, guidance, x, y);
            const std::uint32_t columns = box.right - box.left;
            const std::uint64_t count = std::uint64_t(columns) * (box.bottom - box.top);
            Color lanes[32] = {};
            for (unsigned lane = 0; lane < 32; ++lane)
                for (std::uint64_t i = lane; i < count; i += 32) {
                    const std::uint32_t sx = box.left + i % columns, sy = box.top + i / columns;
                    const Pixel pixel = input[std::size_t(sy) * p.iWidth + sx];
                    const float dx = average.x - pixel.x, dy = average.y - pixel.y, dz = average.z - pixel.z;
                    const float distance = std::sqrt(dx * dx + dy * dy + dz * dz) / 441.6729559f;
                    const float weight = p.lambda == 0.f ? 1.f : p.lambda == 1.f ? distance : std::pow(distance, p.lambda);
                    add(lanes[lane], pixel, contribution(box, weight, sx, sy));
                }
            reduce(lanes);
            if (lanes[0].w == 0.f) output[std::size_t(y) * p.oWidth + x] = quantize(average);
            else {
                normalize(lanes[0]);
                output[std::size_t(y) * p.oWidth + x] = quantize(lanes[0]);
            }
        }
}
