#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

struct ImgPixel {
  std::uint8_t r;
  std::uint8_t g;
  std::uint8_t b;
  std::uint8_t a;

  void set(std::uint8_t rr, std::uint8_t gg, std::uint8_t bb, std::uint8_t aa) {
    r = rr;
    g = gg;
    b = bb;
    a = aa;
  }

  bool operator==(const ImgPixel &other) const {
    return r == other.r && g == other.g && b == other.b && a == other.a;
  }
};

static double fractal_pixel(int width, int height, int x, int y) {
  const double cx = -0.7436;
  const double cy = 0.1319;
  const double magn = 2000000.0;
  const int max_iterations = 1000;

  const double fx = ((double)x - (double)width / 2.0) * (1.0 / magn) + cx;
  const double fy = ((double)y - (double)height / 2.0) * (1.0 / magn) + cy;

  double res = 0.0;
  double nx = 0.0;
  double ny = 0.0;

  for (int i = 0; nx * nx + ny * ny <= 4.0 && i < max_iterations; ++i) {
    const double val = nx * nx - ny * ny + fx;
    ny = 2.0 * nx * ny + fy;
    nx = val;
    res += std::exp(-std::sqrt(nx * nx + ny * ny));
  }
  return res;
}

static void gamma_pixel(ImgPixel &pixel) {
  const float v = (0.3f * pixel.r + 0.59f * pixel.g + 0.11f * pixel.b) / 255.f;
  std::uint8_t gamma = (std::uint8_t)(255.f * v * v);
  pixel.set(gamma, gamma, gamma, gamma);
}

int main(int argc, char *argv[]) {
  if (argc != 5) {
    printf("Usage: %s <image width> <image height> <block size> <repeat>\n", argv[0]);
    return 1;
  }
  const int width = atoi(argv[1]);
  const int height = atoi(argv[2]);
  const int block_size = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
  (void)block_size;

  const int image_size = width * height;
  std::vector<ImgPixel> image((size_t)image_size);

  for (int i = 0; i < image_size; i++) {
    int x = i % width;
    int y = i / width;
    int value = (int)fractal_pixel(width, height, x, y);
    if (value < 0) value = 0;
    if (value > 255) value = 255;
    image[(size_t)i].set((std::uint8_t)value, (std::uint8_t)value,
                         (std::uint8_t)value, (std::uint8_t)value);
  }

  std::vector<ImgPixel> reference = image;
  std::vector<ImgPixel> image2 = image;
  for (int i = 0; i < image_size; i++) {
    gamma_pixel(reference[(size_t)i]);
  }

  float total_time = 0.f;
  for (int rep = 0; rep < repeat; rep++) {
    image2.assign(image.begin(), image.end());
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < image_size; i++) {
      gamma_pixel(image2[(size_t)i]);
    }
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += (float)time;
  }
  printf("Average kernel execution time %f (s)\n", (total_time * 1e-9f) / repeat);

  if (std::equal(reference.begin(), reference.end(), image2.begin())) {
    printf("PASS\n");
  } else {
    printf("FAIL\n");
  }

  return 0;
}
