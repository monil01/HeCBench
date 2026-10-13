// Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. MIT; see LICENSE.
#include "voxelization.h"
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "point clouds require IEEE binary32 floats");

std::vector<float> load_points(const char* filename) {
  std::ifstream file(filename, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error(std::string("Can't open files: ") + filename);
  const auto bytes = file.tellg();
  if (bytes < 0 || bytes % (features * sizeof(float)) != 0 ||
      bytes > static_cast<std::streamoff>(max_points * features * sizeof(float)))
    throw std::runtime_error("point file must contain at most 300000 complete five-float records");
  std::vector<float> points(static_cast<size_t>(bytes) / sizeof(float));
  file.seekg(0);
  if (bytes && !file.read(reinterpret_cast<char*>(points.data()), bytes))
    throw std::runtime_error("incomplete point file read");
  return points;
}

VoxelState::VoxelState(size_t n)
    : hash_keys(n * 2, UINT32_MAX), hash_values(n * 2, UINT32_MAX),
      counts(max_voxels, 0), indices(max_voxels * 4, 0),
      temporary(static_cast<size_t>(max_voxels) * points_per_voxel * features),
      half_features(static_cast<size_t>(max_voxels) * points_per_voxel * features, 0) {
  if (n > max_points) throw std::runtime_error("point capacity exceeded");
  // CUDA uses cudaMemset(..., 0xff), including all unused float slots.
  std::memset(temporary.data(), 0xff, temporary.size() * sizeof(float));
}

static uint64_t hash_key(uint64_t key) {
  key ^= key >> 16;
  key *= 0x85ebca6b;
  key ^= key >> 13;
  key *= 0xc2b2ae35;
  key ^= key >> 16;
  return key;
}

// Build stage checks the floored grid coordinate, rather than comparing
// directly to the continuous maximum range. Preserve binary32 arithmetic.
static bool coordinates(const float* point, int xyz[3]) {
  const float minimum[3] = {-54.0f, -54.0f, -5.0f};
  const float step[3] = {0.075f, 0.075f, 0.2f};
  const int grid[3] = {1440, 1440, 40};
  for (int axis = 0; axis < 3; ++axis) {
    const float coordinate = std::floor((point[axis] - minimum[axis]) / step[axis]);
    // Avoid the CUDA source's undefined NaN/out-of-int float conversion.
    if (!(coordinate >= 0.0f && coordinate < static_cast<float>(grid[axis]))) return false;
    xyz[axis] = static_cast<int>(coordinate);
  }
  return true;
}

static uint32_t offset_key(const int xyz[3]) {
  return static_cast<uint32_t>(xyz[2] * 1440 * 1440 + xyz[1] * 1440 + xyz[0]);
}

static size_t hash_slot(uint32_t key, const VoxelState& state) {
  size_t slot = hash_key(key) % state.hash_keys.size();
  while (state.hash_keys[slot] != UINT32_MAX && state.hash_keys[slot] != key)
    slot = (slot + 1) % state.hash_keys.size();
  return slot;
}

void voxelization_pass(const std::vector<float>& points, VoxelState& state) {
  const size_t count = points.size() / features;
  // Full build kernel then full scatter kernel, in increasing point order.
  for (size_t i = 0; i < count; ++i) {
    int xyz[3];
    if (!coordinates(points.data() + i * features, xyz)) continue;
    const uint32_t key = offset_key(xyz);
    const size_t slot = hash_slot(key, state);
    if (state.hash_keys[slot] == UINT32_MAX) {
      state.hash_keys[slot] = key;
      state.hash_values[slot] = state.valid_num++;
    }
  }
  if (state.valid_num > max_voxels)
    throw std::runtime_error("more than 160000 voxels: CUDA feature extraction exceeds its allocation");
  for (size_t i = 0; i < count; ++i) {
    const float* point = points.data() + i * features;
    if (point[0] < -54.0f || point[0] >= 54.0f ||
        point[1] < -54.0f || point[1] >= 54.0f ||
        point[2] < -5.0f || point[2] >= 3.0f) continue;
    int xyz[3];
    if (!coordinates(point, xyz)) continue;
    const size_t slot = hash_slot(offset_key(xyz), state);
    const uint32_t voxel = state.hash_values[slot];
    if (voxel >= max_voxels) continue;
    const uint32_t current = state.counts[voxel]++;
    if (current < points_per_voxel) {
      const size_t destination = (static_cast<size_t>(voxel) * points_per_voxel + current) * features;
      for (unsigned f = 0; f < features; ++f) state.temporary[destination + f] = point[f];
      state.indices[voxel * 4] = 0;
      for (int axis = 0; axis < 3; ++axis) state.indices[voxel * 4 + axis + 1] = xyz[axis];
    }
  }
}

static uint32_t rounded_shift(uint32_t bits, unsigned shift) {
  const uint32_t quotient = bits >> shift;
  const uint32_t remainder = bits & ((uint32_t(1) << shift) - 1);
  const uint32_t halfway = uint32_t(1) << (shift - 1);
  return quotient + (remainder > halfway || (remainder == halfway && (quotient & 1)));
}

uint16_t float_to_half(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint16_t sign = (bits >> 16) & 0x8000;
  const unsigned exponent = (bits >> 23) & 255;
  const uint32_t fraction = bits & 0x7fffff;
  if (exponent == 255) return fraction ? 0x7fff : static_cast<uint16_t>(sign | 0x7c00);
  int half_exponent = static_cast<int>(exponent) - 127 + 15;
  if (half_exponent >= 31) return sign | 0x7c00;
  if (half_exponent <= 0) {
    if (half_exponent < -10) return sign;
    return static_cast<uint16_t>(sign | rounded_shift(fraction | 0x800000, 14 - half_exponent));
  }
  uint32_t rounded = rounded_shift(fraction, 13);
  if (rounded == 1024) { rounded = 0; ++half_exponent; }
  return static_cast<uint16_t>(sign | (half_exponent << 10) | rounded);
}

void feature_extraction_pass(VoxelState& state) {
  for (uint32_t voxel = 0; voxel < state.valid_num; ++voxel) {
    // Match CUDA's unsigned counter -> signed local and count clamping.
    int count = static_cast<int32_t>(state.counts[voxel]);
    if (count < 0)
      throw std::runtime_error("voxel counter exceeds CUDA feature extraction's signed range");
    if (count > static_cast<int>(points_per_voxel)) {
      state.counts[voxel] = points_per_voxel;
      count = points_per_voxel;
    }
    const size_t base = static_cast<size_t>(voxel) * points_per_voxel * features;
    for (unsigned f = 0; f < features; ++f) {
      float sum = state.temporary[base + f];
      for (int p = 0; p < count - 1; ++p) sum += state.temporary[base + (p + 1) * features + f];
      state.temporary[base + f] = sum / count;
    }
    for (unsigned f = 0; f < features; ++f)
      state.half_features[static_cast<size_t>(voxel) * features + f] = float_to_half(state.temporary[base + f]);
  }
}
