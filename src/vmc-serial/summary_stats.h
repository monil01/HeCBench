#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
// Centered population second moment of the original FP32 block means.
// No clamping or change to the sampled trajectory or reported mean.
struct VmcMoments {
  std::uint64_t count = 0;
  double mean = 0.0, centered_sum = 0.0;
  void add(double value) {
    ++count;
    const double delta = value - mean;
    mean += delta / static_cast<double>(count);
    centered_sum += delta * (value - mean);
  }
  double standard_error() const {
    if (!count) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(centered_sum / static_cast<double>(count) /
                     static_cast<double>(count));
  }
};
