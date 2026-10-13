#pragma once
#include <vector>

struct Entry {
  float key;
  int index;
};

// Descending keys; indexed sorts break equal-key ties by descending index.
std::vector<Entry> serial_sort(const std::vector<float>& input, bool indexed,
                               double& nanoseconds);
