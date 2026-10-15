#include "kernel.h"

void linear_regression(const int nTeams, const float2 *__restrict dataset,
                       float4 *__restrict result)
{
  for (int blk_id = 0; blk_id < nTeams; ++blk_id) {
    float4 interns[TEMP_WORKGROUP_SIZE];
    const size_t loc_size = TEMP_WORKGROUP_SIZE;
    // All lanes initialize before the source's first barrier.
    for (size_t loc_id = 0; loc_id < loc_size; ++loc_id) {
      size_t glob_id = blk_id * loc_size + loc_id;
      interns[loc_id].x = dataset[glob_id].x;
      interns[loc_id].y = dataset[glob_id].y;
      interns[loc_id].z = dataset[glob_id].x * dataset[glob_id].y;
      interns[loc_id].w = dataset[glob_id].x * dataset[glob_id].x;
    }
    for (size_t i = loc_size / 2, old_i = loc_size; i > 0; old_i = i, i /= 2) {
      // Whole barrier-separated level, retaining original odd fold-in order.
      for (size_t loc_id = 0; loc_id < i; ++loc_id) {
        interns[loc_id].x += interns[loc_id + i].x;
        interns[loc_id].y += interns[loc_id + i].y;
        interns[loc_id].z += interns[loc_id + i].z;
        interns[loc_id].w += interns[loc_id + i].w;
        if (loc_id == i - 1 && old_i % 2 != 0) {
          interns[loc_id].x += interns[old_i - 1].x;
          interns[loc_id].y += interns[old_i - 1].y;
          interns[loc_id].z += interns[old_i - 1].z;
          interns[loc_id].w += interns[old_i - 1].w;
        }
      }
    }
    result[blk_id] = interns[0];
  }
}

void rsquared(const int nTeams, const float2 *__restrict dataset,
              const float mean, const float2 equation, float2 *__restrict result)
{
  for (int blk_id = 0; blk_id < nTeams; ++blk_id) {
    float2 dist[TEMP_WORKGROUP_SIZE];
    const size_t loc_size = TEMP_WORKGROUP_SIZE;
    for (size_t loc_id = 0; loc_id < loc_size; ++loc_id) {
      size_t glob_id = blk_id * loc_size + loc_id;
      dist[loc_id].x = powf(dataset[glob_id].y - mean, 2.f);
      float y_estimated = dataset[glob_id].x * equation.y + equation.x;
      dist[loc_id].y = powf(y_estimated - mean, 2.f);
    }
    for (size_t i = loc_size / 2, old_i = loc_size; i > 0; old_i = i, i /= 2) {
      for (size_t loc_id = 0; loc_id < i; ++loc_id) {
        dist[loc_id].x += dist[loc_id + i].x;
        dist[loc_id].y += dist[loc_id + i].y;
        if (loc_id == i - 1 && old_i % 2 != 0) {
          dist[loc_id].x += dist[old_i - 1].x;
          dist[loc_id].y += dist[old_i - 1].y;
        }
      }
    }
    result[blk_id] = dist[0];
  }
}
