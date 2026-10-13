#include "shared.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <vector>

// Independent double-precision geometric area integration, row-by-row rather
// than source linear indices, 32-lane partial sums or production helpers.
void oracle(const Params &p, const Pixel *input, Pixel *output)
{
    const std::size_t count = std::size_t(p.oWidth) * p.oHeight;
    std::vector<Pixel> guidance(count);
    std::vector<double> colors(count * 3), areas(count);
    for (std::uint32_t y = 0; y < p.oHeight; ++y)
        for (std::uint32_t x = 0; x < p.oWidth; ++x) {
            // Preserve the float patch endpoints that define the source input contract.
            const double left = x * p.pWidth, right = std::min(float(p.iWidth), (x + 1) * p.pWidth);
            const double top = y * p.pHeight, bottom = std::min(float(p.iHeight), (y + 1) * p.pHeight);
            const std::size_t out = std::size_t(y) * p.oWidth + x;
            for (int sy = std::floor(top); sy < std::ceil(bottom); ++sy)
                for (int sx = std::floor(left); sx < std::ceil(right); ++sx) {
                    const double overlap_x = std::min(right, sx + 1.) - std::max(left, double(sx));
                    const double overlap_y = std::min(bottom, sy + 1.) - std::max(top, double(sy));
                    const double weight = overlap_x * overlap_y;
                    const Pixel pixel = input[std::size_t(sy) * p.iWidth + sx];
                    colors[out * 3] += pixel.x * weight; colors[out * 3 + 1] += pixel.y * weight;
                    colors[out * 3 + 2] += pixel.z * weight; areas[out] += weight;
                }
            guidance[out] = {static_cast<unsigned char>(colors[out * 3] / areas[out]),
                             static_cast<unsigned char>(colors[out * 3 + 1] / areas[out]),
                             static_cast<unsigned char>(colors[out * 3 + 2] / areas[out])};
        }
    // Build the 3x3 guide filter independently as separable weights [1,2,1].
    for (std::uint32_t y = 0; y < p.oHeight; ++y)
        for (std::uint32_t x = 0; x < p.oWidth; ++x) {
            double average[3] = {}, normalization = 0.;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const long long nx = static_cast<long long>(x) + dx, ny = static_cast<long long>(y) + dy;
                    if (nx < 0 || nx >= p.oWidth || ny < 0 || ny >= p.oHeight) continue;
                    const double weight = (dx == 0 ? 2 : 1) * (dy == 0 ? 2 : 1);
                    const Pixel pixel = guidance[std::size_t(ny) * p.oWidth + nx];
                    average[0] += weight * pixel.x; average[1] += weight * pixel.y;
                    average[2] += weight * pixel.z; normalization += weight;
                }
            for (double &channel : average) channel /= normalization;
            double sum[3] = {}, total = 0.;
            const double left = x * p.pWidth, right = std::min(float(p.iWidth), (x + 1) * p.pWidth);
            const double top = y * p.pHeight, bottom = std::min(float(p.iHeight), (y + 1) * p.pHeight);
            for (int sy = std::floor(top); sy < std::ceil(bottom); ++sy)
                for (int sx = std::floor(left); sx < std::ceil(right); ++sx) {
                    const Pixel pixel = input[std::size_t(sy) * p.iWidth + sx];
                    const double dx = average[0] - pixel.x, dy = average[1] - pixel.y, dz = average[2] - pixel.z;
                    const double distance = std::sqrt(dx * dx + dy * dy + dz * dz) / double(441.6729559f);
                    const double lambda_weight = p.lambda == 0.f ? 1. : std::pow(distance, double(p.lambda));
                    const double weight = lambda_weight * (std::min(right, sx + 1.) - std::max(left, double(sx))) *
                                                         (std::min(bottom, sy + 1.) - std::max(top, double(sy)));
                    sum[0] += pixel.x * weight; sum[1] += pixel.y * weight; sum[2] += pixel.z * weight; total += weight;
                }
            const std::size_t out = std::size_t(y) * p.oWidth + x;
            output[out] = {static_cast<unsigned char>(total == 0. ? average[0] : sum[0] / total),
                           static_cast<unsigned char>(total == 0. ? average[1] : sum[1] / total),
                           static_cast<unsigned char>(total == 0. ? average[2] : sum[2] / total)};
        }
}

Comparison compare(const Pixel *actual, const Pixel *expected, std::uint64_t count)
{
    Comparison result = {0, 0};
    for (std::uint64_t i = 0; i < count; ++i) {
        const int dx = std::abs(int(actual[i].x) - int(expected[i].x));
        const int dy = std::abs(int(actual[i].y) - int(expected[i].y));
        const int dz = std::abs(int(actual[i].z) - int(expected[i].z));
        if (dx || dy || dz) ++result.mismatches;
        result.max_difference = std::max(result.max_difference, std::max(dx, std::max(dy, dz)));
    }
    return result;
}
