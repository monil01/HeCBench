#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static double *generateGaborKernelHost(const unsigned int height,
                                       const unsigned int width,
                                       const unsigned int par_T,
                                       const double par_L,
                                       const double theta) {
  const double sx = (double)par_T / (2.0 * std::sqrt(2.0 * std::log(2.0)));
  const double sy = par_L * sx;
  const double sx_2 = sx * sx;
  const double sy_2 = sy * sy;
  const double fx = 1.0 / (double)par_T;
  const double ctheta = std::cos(theta);
  const double stheta = std::sin(theta);
  const double center_y = (double)height / 2.0;
  const double center_x = (double)width / 2.0;
  const double scale = 1.0 / (2.0 * M_PI * sx * sy);

  double *gabor_spatial = (double *)std::malloc(height * width * sizeof(double));
  if (gabor_spatial == nullptr) {
    return nullptr;
  }

  for (unsigned int y = 0; y < height; y++) {
    const double centered_y = (double)y - center_y;
    for (unsigned int x = 0; x < width; x++) {
      const double centered_x = (double)x - center_x;
      const double u = ctheta * centered_x - stheta * centered_y;
      const double v = ctheta * centered_y + stheta * centered_x;
      gabor_spatial[y * width + x] =
          scale * std::exp(-0.5 * (u * u / sx_2 + v * v / sy_2)) *
          std::cos(2.0 * M_PI * fx * u);
    }
  }

  return gabor_spatial;
}

static double *generateGaborKernelSerial(const int repeat,
                                         const unsigned int height,
                                         const unsigned int width,
                                         const unsigned int par_T,
                                         const double par_L,
                                         const double theta) {
  const double sx = (double)par_T / (2.0 * std::sqrt(2.0 * std::log(2.0)));
  const double sy = par_L * sx;
  const double sx_2 = sx * sx;
  const double sy_2 = sy * sy;
  const double fx = 1.0 / (double)par_T;
  const double ctheta = std::cos(theta);
  const double stheta = std::sin(theta);
  const double center_y = (double)height / 2.0;
  const double center_x = (double)width / 2.0;
  const double scale = 1.0 / (2.0 * M_PI * sx * sy);

  double *gabor_spatial = (double *)std::malloc(height * width * sizeof(double));
  if (gabor_spatial == nullptr) {
    return nullptr;
  }

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    for (unsigned int y = 0; y < height; y++) {
      for (unsigned int x = 0; x < width; x++) {
        const double centered_y = (double)y - center_y;
        const double centered_x = (double)x - center_x;
        const double u = ctheta * centered_x - stheta * centered_y;
        const double v = ctheta * centered_y + stheta * centered_x;
        gabor_spatial[y * width + x] =
            scale * std::exp(-0.5 * (u * u / sx_2 + v * v / sy_2)) *
            std::cos(2.0 * M_PI * fx * u);
      }
    }
  }

  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (us)\n",
              (time * 1e-3f) / repeat);

  return gabor_spatial;
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <height> <width> <repeat>\n", argv[0]);
    return 1;
  }

  const int height = std::atoi(argv[1]);
  const int width = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);

  const unsigned int par_T = 13;
  const double par_L = 2.65;
  const double theta = 45;

  double *h_filter = generateGaborKernelHost(height, width, par_T, par_L, theta);
  double *d_filter =
      generateGaborKernelSerial(repeat, height, width, par_T, par_L, theta);

  if (h_filter == nullptr || d_filter == nullptr) {
    std::printf("allocation failed\n");
    std::free(h_filter);
    std::free(d_filter);
    return 1;
  }

  bool ok = true;
  for (int i = 0; i < width * height; i++) {
    if (std::fabs(h_filter[i] - d_filter[i]) > 1e-3) {
      ok = false;
      break;
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(h_filter);
  std::free(d_filter);
  return 0;
}
