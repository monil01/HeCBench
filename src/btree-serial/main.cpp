/* Copyright(c) 2020, The Regents of the University of California, Davis.
 *
 * Serial CPU reference for the HeCBench btree benchmark. The CUDA/SYCL
 * versions build a map from generated uint32_t keys to identical values,
 * then query it and validate present/missing lookups. This implementation
 * preserves that observable contract without accelerator runtime code.
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

uint32_t parse_u32_arg(const char* value, uint32_t fallback) {
  char* end = nullptr;
  unsigned long parsed = std::strtoul(value, &end, 10);
  if (end == value || *end != '\0' || parsed > std::numeric_limits<uint32_t>::max()) {
    return fallback;
  }
  return static_cast<uint32_t>(parsed);
}

double elapsed_seconds(std::chrono::steady_clock::time_point start,
                       std::chrono::steady_clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

}  // namespace

int main(int argc, char* argv[]) {
  uint32_t numKeys = 1u << 20;
  if (argc > 1) {
    numKeys = parse_u32_arg(argv[1], numKeys);
  }

  std::printf("Building the tree with %u keys\n", numKeys);

  std::mt19937 rng(0);

  std::vector<uint32_t> keys;
  std::vector<uint32_t> values;
  keys.reserve(numKeys);
  values.reserve(numKeys);
  for (uint32_t iKey = 0; iKey < numKeys; iKey++) {
    keys.push_back(iKey);
  }

  std::shuffle(keys.begin(), keys.end(), rng);

  for (uint32_t iKey = 0; iKey < numKeys; iKey++) {
    values.push_back(keys[iKey]);
  }

  uint32_t numQueries = numKeys;
  if (argc > 2) {
    numQueries = parse_u32_arg(argv[2], numQueries);
  }

  std::printf("Searching the tree with %u queries\n", numQueries);

  std::vector<uint32_t> query_keys;
  std::vector<uint32_t> query_results(numQueries, 0);
  query_keys.reserve(static_cast<size_t>(numQueries) * 2u);
  for (uint32_t iKey = 0; iKey < numQueries * 2u; iKey++) {
    query_keys.push_back(iKey);
  }

  std::shuffle(query_keys.begin(), query_keys.end(), rng);

  const auto start = std::chrono::steady_clock::now();

  std::vector<uint32_t> lookup_values(numKeys, 0);
  std::vector<uint8_t> present(numKeys, 0);
  for (uint32_t iKey = 0; iKey < numKeys; iKey++) {
    lookup_values[keys[iKey]] = values[iKey];
    present[keys[iKey]] = 1;
  }

  for (uint32_t iQuery = 0; iQuery < numQueries; iQuery++) {
    const uint32_t key = query_keys[iQuery];
    if (key < numKeys && present[key]) {
      query_results[iQuery] = lookup_values[key];
    } else {
      query_results[iQuery] = 0;
    }
  }

  const auto end = std::chrono::steady_clock::now();
  std::printf("Total device execution time = %.3f s\n", elapsed_seconds(start, end));

  bool ok = true;
  uint32_t exist_count = 0;
  for (uint32_t iKey = 0; iKey < numQueries; iKey++) {
    if (query_keys[iKey] < numKeys) {
      exist_count++;
      if (query_results[iKey] != query_keys[iKey]) {
        ok = false;
        std::printf("Error validating queries (Key = %u, Value = %u) found (Value = %u)\n",
                    query_keys[iKey],
                    query_keys[iKey],
                    query_results[iKey]);
        break;
      }
    } else if (query_results[iKey] != 0) {
      ok = false;
      std::printf(
          "Error validating queries (Key = %u, Value = NOT_FOUND) found (Value = %u)\n",
          query_keys[iKey],
          query_results[iKey]);
      break;
    }
  }

  if (ok) {
    const float exist_percent =
        numQueries ? (float(exist_count) / float(numQueries) * 100.0f) : 0.0f;
    std::printf("PASS. ([%0.2f%%] queries exist in search.)\n", exist_percent);
  }

  const double bytes_used =
      double(lookup_values.size() * sizeof(uint32_t) + present.size() * sizeof(uint8_t));
  std::printf("Tree size: %f GiBs.\n", bytes_used / double(1ull << 30));

  return ok ? 0 : 1;
}
