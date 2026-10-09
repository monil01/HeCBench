#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

struct Vec3i {
  int x;
  int y;
  int z;

  long long long_product() const {
    return static_cast<long long>(x) * static_cast<long long>(y) *
           static_cast<long long>(z);
  }
};

static Vec3i min_vec(const Vec3i a, const Vec3i b) {
  return Vec3i{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
}

static size_t next_multiple(const size_t value, const size_t multiple) {
  return ((value + multiple - 1) / multiple) * multiple;
}

static int parse_positive_int(const char *text, const char *name) {
  char *end = nullptr;
  const long v = std::strtol(text, &end, 10);
  if (*text == '\0' || *end != '\0' || v <= 0 ||
      v > std::numeric_limits<int>::max()) {
    std::fprintf(stderr, "invalid %s: %s\n", name, text);
    std::exit(2);
  }
  return static_cast<int>(v);
}

template <int WIN_SIZE>
static float compute_ssim_point(const int x, const int y, const int z,
                                const float *reference,
                                const float *inference, const Vec3i gdims,
                                const float data_range, const float cov_norm,
                                const float k1, const float k2) {
  float ux = 0.0f;
  float uy = 0.0f;
  float uxx = 0.0f;
  float uyy = 0.0f;
  float uxy = 0.0f;

  for (int kz = 0; kz < WIN_SIZE; ++kz) {
    for (int ky = 0; ky < WIN_SIZE; ++ky) {
      for (int kx = 0; kx < WIN_SIZE; ++kx) {
        const int gx = x + kx;
        const int gy = y + ky;
        const int gz = z + kz;
        const size_t gidx = static_cast<size_t>(gx) +
                            static_cast<size_t>(gy) * gdims.x +
                            static_cast<size_t>(gz) * gdims.x * gdims.y;
        const float fx = reference[gidx];
        const float fy = inference[gidx];

        ux += fx;
        uy += fy;
        uxx += fx * fx;
        uyy += fy * fy;
        uxy += fx * fy;
      }
    }
  }

  const float w = 1.0f / (WIN_SIZE * WIN_SIZE * WIN_SIZE);
  ux *= w;
  uy *= w;
  uxx *= w;
  uyy *= w;
  uxy *= w;

  const float vx = cov_norm * (uxx - ux * ux);
  const float vy = cov_norm * (uyy - uy * uy);
  const float vxy = cov_norm * (uxy - ux * uy);

  const float c1 = (k1 * data_range) * (k1 * data_range);
  const float c2 = (k2 * data_range) * (k2 * data_range);
  const float a1 = 2.0f * ux * uy + c1;
  const float a2 = 2.0f * vxy + c2;
  const float b1 = ux * ux + uy * uy + c1;
  const float b2 = vx + vy + c2;

  return (a1 * a2) / (b1 * b2);
}

int main(int argc, char **argv) {
  constexpr float k1 = 0.01f;
  constexpr float k2 = 0.03f;
  constexpr float data_range = 1.0f;
  constexpr int win_size = 7;
  constexpr int crop = win_size >> 1;
  constexpr int np = win_size * win_size * win_size;
  constexpr float cov_norm = static_cast<float>(np) / (np - 1);

  Vec3i dims{64, 32, 32};
  Vec3i batch{32, 8, 8};

  if (argc != 1 && argc != 4 && argc != 7) {
    std::fprintf(stderr,
                 "usage: %s [dimx dimy dimz [batchx batchy batchz]]\n",
                 argv[0]);
    return 2;
  }
  if (argc >= 4) {
    dims.x = parse_positive_int(argv[1], "dimx");
    dims.y = parse_positive_int(argv[2], "dimy");
    dims.z = parse_positive_int(argv[3], "dimz");
    batch = dims;
  }
  if (argc == 7) {
    batch.x = parse_positive_int(argv[4], "batchx");
    batch.y = parse_positive_int(argv[5], "batchy");
    batch.z = parse_positive_int(argv[6], "batchz");
  }

  if (dims.x < win_size || dims.y < win_size || dims.z < win_size) {
    std::fprintf(stderr, "all dimensions must be at least %d\n", win_size);
    return 2;
  }
  batch = min_vec(batch, dims);

  const Vec3i batch_grid{batch.x + win_size - 1, batch.y + win_size - 1,
                         batch.z + win_size - 1};
  const size_t batch_grid_count =
      next_multiple(static_cast<size_t>(batch_grid.long_product()), 256);

  std::vector<float> grid_reference(batch_grid_count);
  std::vector<float> grid_inference(batch_grid_count);

  std::srand(123);
  for (size_t i = 0; i < batch_grid_count; ++i) {
    grid_reference[i] = std::rand() / static_cast<float>(RAND_MAX);
    grid_inference[i] = grid_reference[i] * 0.75f;
  }

  float ssim_sum = 0.0f;
  long long etime_ns = 0;

  for (int z = crop; z < dims.z - crop; z += batch.z) {
    for (int y = crop; y < dims.y - crop; y += batch.y) {
      for (int x = crop; x < dims.x - crop; x += batch.x) {
        const Vec3i block_offset{x, y, z};
        const Vec3i remaining{dims.x - crop - block_offset.x,
                              dims.y - crop - block_offset.y,
                              dims.z - crop - block_offset.z};
        const Vec3i block = min_vec(batch, remaining);
        const long long block_count = block.long_product();
        if (block_count == 0) {
          continue;
        }

        const Vec3i block_grid{block.x + win_size - 1,
                               block.y + win_size - 1,
                               block.z + win_size - 1};

        const auto start = std::chrono::steady_clock::now();

        for (int bz = 0; bz < block.z; ++bz) {
          for (int by = 0; by < block.y; ++by) {
            for (int bx = 0; bx < block.x; ++bx) {
              ssim_sum += compute_ssim_point<win_size>(
                  bx, by, bz, grid_reference.data(), grid_inference.data(),
                  block_grid, data_range, cov_norm, k1, k2);
            }
          }
        }

        const auto end = std::chrono::steady_clock::now();
        etime_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
                        end - start)
                        .count();
      }
    }
  }

  const long long valid_voxels =
      static_cast<long long>(dims.x - win_size + 1) *
      static_cast<long long>(dims.y - win_size + 1) *
      static_cast<long long>(dims.z - win_size + 1);

  std::printf("Total kernel execution time (s): %lf\n", etime_ns * 1e-9);
  std::printf("Structural Similarity Index Measure: %f\n",
              ssim_sum / static_cast<float>(valid_voxels));

  return 0;
}
