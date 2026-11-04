#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <vector>

using u32 = uint32_t;

template <typename T>
T lane(u32 value, int index) {
  if constexpr (sizeof(T) == 1) {
    return static_cast<T>((value >> (index * 8)) & 0xffu);
  } else if constexpr (sizeof(T) == 2) {
    return static_cast<T>((value >> (index * 16)) & 0xffffu);
  } else {
    return static_cast<T>(value);
  }
}

template <typename T>
u32 pack_lane(T value, int index) {
  using U = std::make_unsigned_t<T>;
  return (static_cast<u32>(static_cast<U>(value)) &
          (sizeof(T) == 1 ? 0xffu : sizeof(T) == 2 ? 0xffffu : 0xffffffffu))
         << (index * sizeof(T) * 8);
}

template <typename T, typename F>
u32 map_lanes(u32 a, F fn) {
  constexpr int lanes = 4 / sizeof(T);
  u32 out = 0;
  for (int i = 0; i < lanes; i++) {
    out |= pack_lane<T>(static_cast<T>(fn(lane<T>(a, i))), i);
  }
  return out;
}

template <typename T, typename F>
u32 map_lanes(u32 a, u32 b, F fn) {
  constexpr int lanes = 4 / sizeof(T);
  u32 out = 0;
  for (int i = 0; i < lanes; i++) {
    out |= pack_lane<T>(static_cast<T>(fn(lane<T>(a, i), lane<T>(b, i))), i);
  }
  return out;
}

template <typename T, typename F>
u32 map_lanes(u32 a, u32 b, u32 c, F fn) {
  constexpr int lanes = 4 / sizeof(T);
  u32 out = 0;
  for (int i = 0; i < lanes; i++) {
    out |= pack_lane<T>(
        static_cast<T>(fn(lane<T>(a, i), lane<T>(b, i), lane<T>(c, i))), i);
  }
  return out;
}

template <typename T>
T saturate_signed(int64_t value) {
  const int64_t lo = static_cast<int64_t>(std::numeric_limits<T>::min());
  const int64_t hi = static_cast<int64_t>(std::numeric_limits<T>::max());
  return static_cast<T>(std::min(std::max(value, lo), hi));
}

template <typename T>
T saturate_unsigned(int64_t value) {
  const int64_t hi = static_cast<int64_t>(std::numeric_limits<T>::max());
  return static_cast<T>(std::min(std::max<int64_t>(value, 0), hi));
}

template <typename T>
T abs_lane(T x) {
  if constexpr (std::is_signed_v<T>) {
    if (x == std::numeric_limits<T>::min()) {
      return x;
    }
    return static_cast<T>(x < 0 ? -x : x);
  } else {
    return x;
  }
}

template <typename T>
T abs_sat_lane(T x) {
  if constexpr (std::is_signed_v<T>) {
    if (x == std::numeric_limits<T>::min()) {
      return std::numeric_limits<T>::max();
    }
    return static_cast<T>(x < 0 ? -x : x);
  } else {
    return x;
  }
}

template <typename T>
T neg_lane(T x) {
  return static_cast<T>(-x);
}

template <typename T>
T neg_sat_lane(T x) {
  if constexpr (std::is_signed_v<T>) {
    if (x == std::numeric_limits<T>::min()) {
      return std::numeric_limits<T>::max();
    }
  }
  return static_cast<T>(-x);
}

template <typename T>
T add_sat(T a, T b) {
  if constexpr (std::is_signed_v<T>) {
    return saturate_signed<T>(static_cast<int64_t>(a) + static_cast<int64_t>(b));
  } else {
    return saturate_unsigned<T>(static_cast<int64_t>(a) + static_cast<int64_t>(b));
  }
}

template <typename T>
T sub_sat(T a, T b) {
  if constexpr (std::is_signed_v<T>) {
    return saturate_signed<T>(static_cast<int64_t>(a) - static_cast<int64_t>(b));
  } else {
    return saturate_unsigned<T>(static_cast<int64_t>(a) - static_cast<int64_t>(b));
  }
}

template <typename T>
T absdiff(T a, T b) {
  int64_t diff = static_cast<int64_t>(a) - static_cast<int64_t>(b);
  if (diff < 0) diff = -diff;
  return static_cast<T>(diff);
}

template <typename T>
T avg(T a, T b) {
  if constexpr (std::is_signed_v<T>) {
    int64_t sum = static_cast<int64_t>(a) + static_cast<int64_t>(b);
    return static_cast<T>((sum + (sum >= 0 ? 1 : 0)) >> 1);
  } else {
    return static_cast<T>((static_cast<uint64_t>(a) + static_cast<uint64_t>(b) + 1) >> 1);
  }
}

template <typename T>
T cmp_mask(bool pred) {
  return pred ? static_cast<T>(~static_cast<std::make_unsigned_t<T>>(0)) : static_cast<T>(0);
}

template <typename T>
T set_pred(bool pred) {
  return pred ? static_cast<T>(1) : static_cast<T>(0);
}

template <typename T>
u32 sum_absdiff(u32 a, u32 b) {
  constexpr int lanes = 4 / sizeof(T);
  uint32_t sum = 0;
  for (int i = 0; i < lanes; i++) {
    int64_t diff = static_cast<int64_t>(lane<T>(a, i)) - static_cast<int64_t>(lane<T>(b, i));
    sum += static_cast<uint32_t>(diff < 0 ? -diff : diff);
  }
  return sum;
}

template <typename T>
T relu(T value) {
  if constexpr (std::is_signed_v<T>) {
    return std::max<T>(value, 0);
  } else {
    return value;
  }
}

template <typename T>
u32 addmax(u32 a, u32 b, u32 c, bool relu_result) {
  return map_lanes<T>(a, b, c, [=](T x, T y, T z) {
    T value = std::max<T>(static_cast<T>(x + y), z);
    return relu_result ? relu(value) : value;
  });
}

template <typename T>
u32 addmin(u32 a, u32 b, u32 c, bool relu_result) {
  return map_lanes<T>(a, b, c, [=](T x, T y, T z) {
    T value = std::min<T>(static_cast<T>(x + y), z);
    return relu_result ? relu(value) : value;
  });
}

template <typename T>
u32 max3(u32 a, u32 b, u32 c, bool relu_result) {
  return map_lanes<T>(a, b, c, [=](T x, T y, T z) {
    T value = std::max<T>(std::max<T>(x, y), z);
    return relu_result ? relu(value) : value;
  });
}

template <typename T>
u32 min3(u32 a, u32 b, u32 c, bool relu_result) {
  return map_lanes<T>(a, b, c, [=](T x, T y, T z) {
    T value = std::min<T>(std::min<T>(x, y), z);
    return relu_result ? relu(value) : value;
  });
}

template <typename T>
u32 bimextreme(u32 a, u32 b, bool want_max, bool *pred_hi, bool *pred_lo) {
  constexpr int lanes = 4 / sizeof(T);
  u32 out = 0;
  for (int i = 0; i < lanes; i++) {
    T x = lane<T>(a, i);
    T y = lane<T>(b, i);
    bool choose_a = want_max ? (x >= y) : (x <= y);
    out |= pack_lane<T>(choose_a ? x : y, i);
    if (sizeof(T) == 2) {
      if (i == 0 && pred_lo) *pred_lo = choose_a;
      if (i == 1 && pred_hi) *pred_hi = choose_a;
    } else if (pred_lo) {
      *pred_lo = choose_a;
    }
  }
  if (sizeof(T) == 4 && pred_hi) *pred_hi = pred_lo ? *pred_lo : false;
  return out;
}

u32 simd_intrinsics_one(u32 a, int i) {
  u32 b = a + ((i % 2) ? 1u : static_cast<u32>(-1));
  u32 c = a ^ b;
  u32 r;

  r  = map_lanes<int16_t>(a, abs_lane<int16_t>);
  r ^= map_lanes<int8_t>(a, abs_lane<int8_t>);
  r ^= map_lanes<int16_t>(a, b, absdiff<int16_t>);
  r ^= map_lanes<int8_t>(a, b, absdiff<int8_t>);
  r ^= map_lanes<uint16_t>(a, b, absdiff<uint16_t>);
  r ^= map_lanes<uint8_t>(a, b, absdiff<uint8_t>);
  r ^= map_lanes<int16_t>(a, abs_sat_lane<int16_t>);
  r ^= map_lanes<int8_t>(a, abs_sat_lane<int8_t>);
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return static_cast<int16_t>(x + y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return static_cast<int8_t>(x + y); });
  r ^= map_lanes<int16_t>(a, b, add_sat<int16_t>);
  r ^= map_lanes<int8_t>(a, b, add_sat<int8_t>);
  r ^= map_lanes<uint16_t>(a, b, add_sat<uint16_t>);
  r ^= map_lanes<uint8_t>(a, b, add_sat<uint8_t>);
  r ^= map_lanes<int16_t>(a, b, avg<int16_t>);
  r ^= map_lanes<int8_t>(a, b, avg<int8_t>);
  r ^= map_lanes<uint16_t>(a, b, avg<uint16_t>);
  r ^= map_lanes<uint8_t>(a, b, avg<uint8_t>);
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return cmp_mask<int16_t>(x == y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return cmp_mask<int8_t>(x == y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return cmp_mask<int16_t>(x >= y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return cmp_mask<int8_t>(x >= y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return cmp_mask<uint16_t>(x >= y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return cmp_mask<uint8_t>(x >= y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return cmp_mask<int16_t>(x > y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return cmp_mask<int8_t>(x > y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return cmp_mask<uint16_t>(x > y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return cmp_mask<uint8_t>(x > y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return cmp_mask<int16_t>(x <= y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return cmp_mask<int8_t>(x <= y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return cmp_mask<uint16_t>(x <= y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return cmp_mask<uint8_t>(x <= y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return cmp_mask<int16_t>(x < y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return cmp_mask<int8_t>(x < y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return cmp_mask<uint16_t>(x < y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return cmp_mask<uint8_t>(x < y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return cmp_mask<int16_t>(x != y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return cmp_mask<int8_t>(x != y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return static_cast<uint16_t>((static_cast<uint32_t>(x) + y) >> 1); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return static_cast<uint8_t>((static_cast<uint16_t>(x) + y) >> 1); });
  r ^= addmax<int16_t>(a, b, c, false);
  r ^= addmax<int16_t>(a, b, c, true);
  r ^= std::max<int32_t>(static_cast<int32_t>(a + b), static_cast<int32_t>(c));
  r ^= std::max<int32_t>(std::max<int32_t>(static_cast<int32_t>(a + b), static_cast<int32_t>(c)), 0);
  r ^= addmax<uint16_t>(a, b, c, false);
  r ^= std::max<u32>(a + b, c);
  r ^= addmin<int16_t>(a, b, c, false);
  r ^= addmin<int16_t>(a, b, c, true);
  r ^= std::min<int32_t>(static_cast<int32_t>(a + b), static_cast<int32_t>(c));
  r ^= std::max<int32_t>(std::min<int32_t>(static_cast<int32_t>(a + b), static_cast<int32_t>(c)), 0);
  r ^= addmin<uint16_t>(a, b, c, false);
  r ^= std::min<u32>(a + b, c);

  bool pred = false, pred_hi = false, pred_lo = false;
  r ^= bimextreme<int16_t>(a, b, true, &pred_hi, &pred_lo);
  r ^= bimextreme<int32_t>(a, b, true, nullptr, &pred);
  r ^= bimextreme<uint16_t>(a, b, true, &pred_hi, &pred_lo);
  r ^= bimextreme<uint32_t>(a, b, true, nullptr, &pred);
  r ^= bimextreme<int16_t>(a, b, false, &pred_hi, &pred_lo);
  r ^= bimextreme<int32_t>(a, b, false, nullptr, &pred);
  r ^= bimextreme<uint16_t>(a, b, false, &pred_hi, &pred_lo);
  r ^= bimextreme<uint32_t>(a, b, false, nullptr, &pred);
  r ^= max3<int16_t>(a, b, c, false);
  r ^= max3<int16_t>(a, b, c, true);
  r ^= std::max<int32_t>(std::max<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)), static_cast<int32_t>(c));
  r ^= std::max<int32_t>(std::max<int32_t>(std::max<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)), static_cast<int32_t>(c)), 0);
  r ^= max3<uint16_t>(a, b, c, false);
  r ^= std::max<u32>(std::max<u32>(a, b), c);
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return relu<int16_t>(std::max<int16_t>(x, y)); });
  r ^= static_cast<u32>(std::max<int32_t>(std::max<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)), 0));
  r ^= min3<int16_t>(a, b, c, false);
  r ^= min3<int16_t>(a, b, c, true);
  r ^= std::min<int32_t>(std::min<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)), static_cast<int32_t>(c));
  r ^= std::max<int32_t>(std::min<int32_t>(std::min<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)), static_cast<int32_t>(c)), 0);
  r ^= min3<uint16_t>(a, b, c, false);
  r ^= std::min<u32>(std::min<u32>(a, b), c);
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return relu<int16_t>(std::min<int16_t>(x, y)); });
  r ^= static_cast<u32>(std::max<int32_t>(std::min<int32_t>(static_cast<int32_t>(a), static_cast<int32_t>(b)), 0));
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return std::max<int16_t>(x, y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return std::max<int8_t>(x, y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return std::max<uint16_t>(x, y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return std::max<uint8_t>(x, y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return std::min<int16_t>(x, y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return std::min<int8_t>(x, y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return std::min<uint16_t>(x, y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return std::min<uint8_t>(x, y); });
  r ^= map_lanes<int16_t>(a, neg_lane<int16_t>);
  r ^= map_lanes<int8_t>(a, neg_lane<int8_t>);
  r ^= map_lanes<int16_t>(a, neg_sat_lane<int16_t>);
  r ^= map_lanes<int8_t>(a, neg_sat_lane<int8_t>);
  r ^= sum_absdiff<int16_t>(a, b);
  r ^= sum_absdiff<int8_t>(a, b);
  r ^= sum_absdiff<uint16_t>(a, b);
  r ^= sum_absdiff<uint8_t>(a, b);
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return set_pred<int16_t>(x == y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return set_pred<int8_t>(x == y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return set_pred<int16_t>(x >= y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return set_pred<int8_t>(x >= y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return set_pred<uint16_t>(x >= y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return set_pred<uint8_t>(x >= y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return set_pred<int16_t>(x > y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return set_pred<int8_t>(x > y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return set_pred<uint16_t>(x > y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return set_pred<uint8_t>(x > y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return set_pred<int16_t>(x <= y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return set_pred<int8_t>(x <= y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return set_pred<uint16_t>(x <= y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return set_pred<uint8_t>(x <= y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return set_pred<int16_t>(x < y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return set_pred<int8_t>(x < y); });
  r ^= map_lanes<uint16_t>(a, b, [](uint16_t x, uint16_t y) { return set_pred<uint16_t>(x < y); });
  r ^= map_lanes<uint8_t>(a, b, [](uint8_t x, uint8_t y) { return set_pred<uint8_t>(x < y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return set_pred<int16_t>(x != y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return set_pred<int8_t>(x != y); });
  r ^= map_lanes<int16_t>(a, b, [](int16_t x, int16_t y) { return static_cast<int16_t>(x - y); });
  r ^= map_lanes<int8_t>(a, b, [](int8_t x, int8_t y) { return static_cast<int8_t>(x - y); });
  r ^= map_lanes<int16_t>(a, b, sub_sat<int16_t>);
  r ^= map_lanes<int8_t>(a, b, sub_sat<int8_t>);
  r ^= map_lanes<uint16_t>(a, b, sub_sat<uint16_t>);
  r ^= map_lanes<uint8_t>(a, b, sub_sat<uint8_t>);

  return r;
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    printf("Usage: %s <number of elements> <repeat>\n", argv[0]);
    return 1;
  }
  const int n = atoi(argv[1]);
  const int repeat = atoi(argv[2]);
  if (n < 0 || repeat <= 0) {
    printf("Invalid arguments\n");
    return 1;
  }

  std::vector<u32> input(n);
  std::vector<u32> output(n);
  for (int i = 0; i < n; i++) {
    input[i] = 0x1234aba5u ^ static_cast<u32>((i < n / 2) ? -i : i);
  }

  auto start = std::chrono::steady_clock::now();
  for (int rep = 0; rep < repeat; rep++) {
    for (int i = 0; i < n; i++) {
      output[i] = simd_intrinsics_one(input[i], i);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of the SIMD intrinsics kernel: %f (us)\n",
         (time * 1e-3f) / repeat);

  u32 checksum = 0;
  for (int i = 0; i < n; i++) {
    checksum ^= output[i];
  }
  printf("Checksum = %x\n", checksum);

  return 0;
}
