#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

float sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

float initial_value(int x, int y, int z) {
  const int v = (x * 17 + y * 13 + z * 7) % 23;
  return 0.05f * static_cast<float>(v) - 0.55f;
}

std::size_t aligned_pitch_elems(int width) {
  const std::size_t row_bytes = static_cast<std::size_t>(width) * sizeof(float);
  const std::size_t aligned = (row_bytes + 63U) & ~std::size_t{63U};
  return aligned / sizeof(float);
}

void initialize_pitched2d(std::vector<float>& data, std::size_t pitch_elems,
                          int width, int height) {
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      data[static_cast<std::size_t>(r) * pitch_elems + c] =
          initial_value(c, r, 0);
    }
  }
}

void initialize_simple2d(std::vector<float>& data, int width, int height) {
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      data[static_cast<std::size_t>(r) * width + c] = initial_value(c, r, 0);
    }
  }
}

void parallel_pitched2d_access(std::vector<float>& data,
                               std::size_t pitch_elems, int width,
                               int height) {
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      float& value = data[static_cast<std::size_t>(r) * pitch_elems + c];
      value = sigmoid(value);
    }
  }
}

void parallel_simple2d_access(std::vector<float>& data, int width, int height) {
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      float& value = data[static_cast<std::size_t>(r) * width + c];
      value = sigmoid(value);
    }
  }
}

void initialize_pitched3d(std::vector<float>& data, std::size_t pitch_elems,
                          int width, int height, int depth) {
  const std::size_t slice_pitch = pitch_elems * static_cast<std::size_t>(height);
  for (int z = 0; z < depth; ++z) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        data[static_cast<std::size_t>(z) * slice_pitch +
             static_cast<std::size_t>(y) * pitch_elems + x] =
            initial_value(x, y, z);
      }
    }
  }
}

void initialize_simple3d(std::vector<float>& data, int width, int height,
                         int depth) {
  for (int z = 0; z < depth; ++z) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        data[(static_cast<std::size_t>(z) * height + y) * width + x] =
            initial_value(x, y, z);
      }
    }
  }
}

void parallel_pitched3d_access(std::vector<float>& data,
                               std::size_t pitch_elems, int width, int height,
                               int depth) {
  const std::size_t slice_pitch = pitch_elems * static_cast<std::size_t>(height);
  for (int z = 0; z < depth; ++z) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float& value = data[static_cast<std::size_t>(z) * slice_pitch +
                            static_cast<std::size_t>(y) * pitch_elems + x];
        value = sigmoid(value);
      }
    }
  }
}

void parallel_simple3d_access(std::vector<float>& data, int width, int height,
                              int depth) {
  for (int z = 0; z < depth; ++z) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float& value = data[(static_cast<std::size_t>(z) * height + y) * width + x];
        value = sigmoid(value);
      }
    }
  }
}

double checksum_pitched2d(const std::vector<float>& data,
                          std::size_t pitch_elems, int width, int height) {
  double sum = 0.0;
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      sum += data[static_cast<std::size_t>(r) * pitch_elems + c];
    }
  }
  return sum;
}

double checksum_simple(const std::vector<float>& data) {
  double sum = 0.0;
  for (float value : data) {
    sum += value;
  }
  return sum;
}

double checksum_pitched3d(const std::vector<float>& data,
                          std::size_t pitch_elems, int width, int height,
                          int depth) {
  const std::size_t slice_pitch = pitch_elems * static_cast<std::size_t>(height);
  double sum = 0.0;
  for (int z = 0; z < depth; ++z) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        sum += data[static_cast<std::size_t>(z) * slice_pitch +
                    static_cast<std::size_t>(y) * pitch_elems + x];
      }
    }
  }
  return sum;
}

bool close_enough(double a, double b) {
  const double diff = std::fabs(a - b);
  const double scale = std::fmax(1.0, std::fmax(std::fabs(a), std::fabs(b)));
  return diff <= 1.0e-6 * scale;
}

bool malloc2d(int repeat, int width, int height) {
  std::printf("Dimension: (%d %d)\n", width, height);

  const std::size_t pitch_elems = aligned_pitch_elems(width);
  std::vector<float> pitched(pitch_elems * static_cast<std::size_t>(height));
  std::vector<float> simple(static_cast<std::size_t>(width) * height);
  initialize_pitched2d(pitched, pitch_elems, width, height);
  initialize_simple2d(simple, width, height);

  parallel_pitched2d_access(pitched, pitch_elems, width, height);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    parallel_pitched2d_access(pitched, pitch_elems, width, height);
  }
  auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  parallel_simple2d_access(simple, width, height);
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    parallel_simple2d_access(simple, width, height);
  }
  end = std::chrono::steady_clock::now();
  const auto time2 =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average execution time (pitched vs simple): %f %f (us)\n",
              (time * 1e-3) / repeat, (time2 * 1e-3) / repeat);

  const double pitched_sum = checksum_pitched2d(pitched, pitch_elems, width, height);
  const double simple_sum = checksum_simple(simple);
  std::printf("Checksum (pitched vs simple): %.9e %.9e\n", pitched_sum,
              simple_sum);
  return close_enough(pitched_sum, simple_sum);
}

bool malloc3d(int repeat, int width, int height, int depth) {
  std::printf("Dimension: (%d %d %d)\n", width, height, depth);

  const std::size_t pitch_elems = aligned_pitch_elems(width);
  const std::size_t pitched_size =
      pitch_elems * static_cast<std::size_t>(height) * depth;
  const std::size_t simple_size =
      static_cast<std::size_t>(width) * height * depth;
  std::vector<float> pitched(pitched_size);
  std::vector<float> simple(simple_size);
  initialize_pitched3d(pitched, pitch_elems, width, height, depth);
  initialize_simple3d(simple, width, height, depth);

  parallel_pitched3d_access(pitched, pitch_elems, width, height, depth);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    parallel_pitched3d_access(pitched, pitch_elems, width, height, depth);
  }
  auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  parallel_simple3d_access(simple, width, height, depth);
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    parallel_simple3d_access(simple, width, height, depth);
  }
  end = std::chrono::steady_clock::now();
  const auto time2 =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::printf("Average execution time (pitched vs simple): %f %f (us)\n",
              (time * 1e-3) / repeat, (time2 * 1e-3) / repeat);

  const double pitched_sum =
      checksum_pitched3d(pitched, pitch_elems, width, height, depth);
  const double simple_sum = checksum_simple(simple);
  std::printf("Checksum (pitched vs simple): %.9e %.9e\n", pitched_sum,
              simple_sum);
  return close_enough(pitched_sum, simple_sum);
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat < 1) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int w[] = {227, 256, 720, 768, 854, 1280, 1440, 1920, 2048, 3840, 4096};
  const int h[] = {227, 256, 480, 576, 480, 720, 1080, 1080, 1080, 2160, 2160};
  const int d[] = {1, 3};

  bool ok = true;
  for (int i = 0; i < 11; ++i) {
    ok = malloc2d(repeat, w[i], h[i]) && ok;
  }

  for (int i = 0; i < 11; ++i) {
    for (int j = 0; j < 2; ++j) {
      ok = malloc3d(repeat, w[i], h[i], d[j]) && ok;
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 2;
}
