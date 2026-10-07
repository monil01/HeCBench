#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define COL_P_X 0
#define COL_P_Y 1
#define COL_P_Z 2
#define COL_N_X 3
#define COL_N_Y 4
#define COL_N_Z 5
#define COL_RSQ 6
#define COL_DIM 7

static void surfel_render(const float *surfels, int n, float f, int w, int h,
                          float *dst) {
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const float ray_x = (float)x - (w - 1) * 0.5f;
      const float ray_y = (float)y - (h - 1) * 0.5f;
      const float ray_z = f;
      float d_min = 1e20f;

      for (int i = 0; i < n; i++) {
        const float px = surfels[i * COL_DIM + COL_P_X];
        const float py = surfels[i * COL_DIM + COL_P_Y];
        const float pz = surfels[i * COL_DIM + COL_P_Z];
        const float nx = surfels[i * COL_DIM + COL_N_X];
        const float ny = surfels[i * COL_DIM + COL_N_Y];
        const float nz = surfels[i * COL_DIM + COL_N_Z];
        const float r_sq_max = surfels[i * COL_DIM + COL_RSQ];
        const float p_dot_n = px * nx + py * ny + pz * nz;
        const float ray_dot_n = ray_x * nx + ray_y * ny + ray_z * nz;
        const float alpha = p_dot_n / ray_dot_n;
        const float dx = ray_x * alpha - px;
        const float dy = ray_y * alpha - py;
        const float dz = ray_z * alpha - pz;
        const float t = ray_z * alpha;
        const float r_sq = dx * dx + dy * dy + dz * dz;
        if (r_sq < r_sq_max && t < d_min) {
          d_min = t;
        }
      }

      dst[y * w + x] = d_min > 100.0f ? 0.0f : d_min;
    }
  }
}

int main(int argc, char **argv) {
  if (argc != 5) {
    std::printf("Usage: %s <number of surfels> <output width> <output height> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = std::atoi(argv[1]);
  const int w = std::atoi(argv[2]);
  const int h = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);
  const int src_size = n * COL_DIM;
  const int dst_size = w * h;

  std::vector<float> surfels(src_size);
  std::vector<float> dst(dst_size);
  std::vector<float> expected(dst_size);

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dis1(-5.0f, 5.0f);
  std::uniform_real_distribution<float> dis2(0.3f, 5.0f);
  std::uniform_real_distribution<float> dis3(-1.0f, 1.0f);
  std::uniform_real_distribution<float> dis4(4e-4f, 2.5e-3f);
  for (int i = 0; i < n; i++) {
    surfels[i * COL_DIM + COL_P_X] = dis1(gen);
    surfels[i * COL_DIM + COL_P_Y] = dis1(gen);
    surfels[i * COL_DIM + COL_P_Z] = dis2(gen);
    const float nx = dis3(gen);
    const float ny = dis3(gen);
    const float nz = dis3(gen);
    const float s = std::sqrt(nx * nx + ny * ny + nz * nz);
    surfels[i * COL_DIM + COL_N_X] = nx / s;
    surfels[i * COL_DIM + COL_N_Y] = ny / s;
    surfels[i * COL_DIM + COL_N_Z] = nz / s;
    surfels[i * COL_DIM + COL_RSQ] = dis4(gen);
  }

  const float inverse_focal_length[3] = {0.005f, 0.02f, 0.036f};
  bool ok = true;

  std::printf("-------------------------------------\n");
  std::printf(" surfelRenderTest with type float32  \n");
  std::printf("-------------------------------------\n");

  for (int f = 0; f < 3; f++) {
    std::printf("\nf = %d\n", f);
    surfel_render(surfels.data(), n, inverse_focal_length[f], w, h,
                  expected.data());

    const auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; r++) {
      surfel_render(surfels.data(), n, inverse_focal_length[f], w, h,
                    dst.data());
    }
    const auto end = std::chrono::steady_clock::now();
    const double time_ns =
        (double)std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::printf("Average kernel execution time: %f (ms)\n",
                (time_ns * 1e-6) / repeat);

    for (int i = 0; i < dst_size; i++) {
      if (std::fabs(dst[i] - expected[i]) > 1e-3f) {
        std::printf("%f %f\n", dst[i], expected[i]);
        ok = false;
        break;
      }
    }
    if (!ok) {
      break;
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
