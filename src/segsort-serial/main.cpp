#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

using index_t = int;
using offset_t = int;
using key_t = int;
using val_t = uint64_t;

template <class K, class T>
void gold_segsort(std::vector<K>& key, std::vector<T>& val,
                  const std::vector<offset_t>& seg, index_t num_segs)
{
  std::vector<std::pair<K, T>> pairs;
  for (index_t i = 0; i < num_segs; i++) {
    const offset_t st = seg[i];
    const offset_t ed = seg[i + 1];
    pairs.reserve(ed - st);
    for (offset_t j = st; j < ed; j++) {
      pairs.emplace_back(key[j], val[j]);
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const std::pair<K, T>& a, const std::pair<K, T>& b) {
                       return a.first < b.first;
                     });
    for (offset_t j = st; j < ed; j++) {
      key[j] = pairs[j - st].first;
      val[j] = pairs[j - st].second;
    }
    pairs.clear();
  }
}

template <class K>
void gold_segsort(std::vector<K>& key, const std::vector<offset_t>& seg, index_t num_segs)
{
  for (index_t i = 0; i < num_segs; i++) {
    const offset_t st = seg[i];
    const offset_t ed = seg[i + 1];
    std::stable_sort(key.begin() + st, key.begin() + ed,
                     [](K a, K b) { return a < b; });
  }
}

template <class K, class T>
void sort_vals_of_same_key(const std::vector<K>& key, std::vector<T>& val,
                           const std::vector<offset_t>& seg, index_t num_segs)
{
  for (index_t seg_idx = 0; seg_idx < num_segs; seg_idx++) {
    const offset_t st = seg[seg_idx];
    const offset_t ed = seg[seg_idx + 1];
    for (offset_t i = st; i < ed;) {
      auto range = std::equal_range(key.begin() + st, key.begin() + ed, key[i]);
      const offset_t i_st = static_cast<offset_t>(std::distance(key.begin(), range.first));
      const offset_t i_ed = static_cast<offset_t>(std::distance(key.begin(), range.second));
      std::sort(val.begin() + i_st, val.begin() + i_ed, [](T a, T b) { return a < b; });
      i += i_ed - i_st;
    }
  }
}

int segsort(index_t num_elements, bool keys_only)
{
  const int seed = -278642091;
  std::cout << "seed: " << seed << '\n';
  std::mt19937 gen(seed);
  std::uniform_int_distribution<int> dis(0, num_elements);

  std::vector<key_t> key(num_elements, 0);
  for (auto& k : key) {
    k = dis(gen);
  }
  std::vector<key_t> key_h = key;

  const offset_t max_seg_sz = 5000;
  const offset_t min_seg_sz = 0;
  std::uniform_int_distribution<> seg_dis(min_seg_sz, max_seg_sz);
  std::vector<offset_t> seg;
  offset_t off = 0;
  while (off < num_elements) {
    seg.push_back(off);
    const offset_t sz = seg_dis(gen);
    off = seg.back() + sz;
  }
  seg.push_back(num_elements);

  const index_t num_segs = static_cast<index_t>(seg.size() - 1);
  std::printf("synthesized segments # %d (max_size: %d, min_size: %d)\n",
              num_segs, max_seg_sz, min_seg_sz);

  std::vector<val_t> val;
  std::vector<val_t> val_h;
  if (!keys_only) {
    val.resize(num_elements, 0);
    for (auto& v : val) {
      v = static_cast<val_t>(dis(gen));
    }
    val_h = val;
  }

  auto start = std::chrono::steady_clock::now();
  if (keys_only) {
    gold_segsort(key_h, seg, num_segs);
  } else {
    gold_segsort(key_h, val_h, seg, num_segs);
  }
  auto end = std::chrono::steady_clock::now();

  if (keys_only) {
    gold_segsort(key, seg, num_segs);
  } else {
    gold_segsort(key, val, seg, num_segs);
  }

  index_t cnt = 0;
  for (index_t i = 0; i < num_elements; i++) {
    if (key[i] != key_h[i]) {
      cnt++;
    }
  }
  if (cnt != 0) {
    std::printf("[NOT PASSED] checking keys: #err = %i (%4.2f%% #nnz)\n",
                cnt, 100.0 * static_cast<double>(cnt) / num_elements);
  } else {
    std::printf("[PASSED] checking keys\n");
  }

  if (!keys_only) {
    sort_vals_of_same_key(key, val, seg, num_segs);
    sort_vals_of_same_key(key, val_h, seg, num_segs);
    cnt = 0;
    for (index_t i = 0; i < num_elements; i++) {
      if (val[i] != val_h[i]) {
        cnt++;
      }
    }
    if (cnt != 0) {
      std::printf("[NOT PASSED] checking vals: #err = %i (%4.2f%% #nnz)\n",
                  cnt, 100.0 * static_cast<double>(cnt) / num_elements);
    } else {
      std::printf("[PASSED] checking vals\n");
    }
  }

  const auto elapsed_us =
      std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(end - start).count();
  std::printf("Serial segmented sort time: %lf (us)\n", elapsed_us);

  return 0;
}

int segsort_keys(index_t num_elements)
{
  return segsort(num_elements, true);
}

int segsort_pairs(index_t num_elements)
{
  return segsort(num_elements, false);
}

int main(int argc, char* argv[])
{
  index_t num_elements = 1 << 25;
  if (argc > 1) {
    num_elements = std::atoi(argv[1]);
  }
  if (num_elements <= 0) {
    num_elements = 1;
  }

  std::printf("The number of elements is %d\n", num_elements);

  std::printf("Running key only test\n");
  segsort_keys(num_elements);

  std::printf("\nRunning key-value test\n");
  segsort_pairs(num_elements);

  return 0;
}
