#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

constexpr size_t max_points = 300000;
constexpr unsigned max_voxels = 160000;
constexpr unsigned features = 5;
constexpr unsigned points_per_voxel = 10;
struct VoxelState {
  std::vector<uint32_t> hash_keys, hash_values, counts, indices;
  std::vector<float> temporary;
  std::vector<uint16_t> half_features;
  uint32_t valid_num = 0;
  explicit VoxelState(size_t point_count);
};
std::vector<float> load_points(const char* filename);
void voxelization_pass(const std::vector<float>& points, VoxelState& state);
void feature_extraction_pass(VoxelState& state);
uint16_t float_to_half(float value);
