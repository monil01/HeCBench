// Separate mathematical oracle: direct complex dot products in long double,
// row-major y-outer/x-inner traversal of original inputs. Production FP64
// retains source a-outer/b-inner order and uses byte-verified packed inputs.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <cstdio>
#include <limits>

static_assert(sizeof(PRECISION) == 8 && sizeof(PRECISION2) == 16, "source Double contract");
static_assert(NPOINTS == 40000 && GCF_DIM == 256 && IMG_SIZE == 8192 &&
              GCF_GRID == 8 && REPEAT == 100, "no reduced standard constants");

static void mathematical_oracle(const PRECISION2 &point, const PRECISION2 *img,
                                const PRECISION2 *gcf, long double &real,
                                long double &imaginary) {
  int x = static_cast<int>(std::floor(point.x));
  int y = static_cast<int>(std::floor(point.y));
  int sx = static_cast<int>(std::floor(8.0 * (point.x - x)));
  int sy = static_cast<int>(std::floor(8.0 * (point.y - y)));
  size_t cell = size_t(sy * 8 + sx) * 65536;
  real = 0; imaginary = 0;
  for (int dy = -128; dy < 128; ++dy)
    for (int dx = -128; dx < 128; ++dx) {
      int ix = x + dx, iy = y + dy;
      if (ix < 0 || iy < 0 || ix >= 8192 || iy >= 8192) continue;
      const PRECISION2 &pixel = img[size_t(iy) * 8192 + ix];
      const PRECISION2 &weight = gcf[cell + size_t(dy + 128) * 256 + dx + 128];
      long double pr = pixel.x, pi = pixel.y, wr = weight.x, wi = weight.y;
      real += pr * wr - pi * wi;
      imaginary += pr * wi + wr * pi;
    }
}

int main() {
  size_t padding = size_t(IMG_SIZE) * GCF_DIM + GCF_DIM;
  size_t image_elements = size_t(IMG_SIZE) * IMG_SIZE;
  PRECISION2 *base = static_cast<PRECISION2*>(std::malloc((image_elements + 2 * padding) * sizeof(PRECISION2)));
  PRECISION2 *gcf = static_cast<PRECISION2*>(std::malloc(size_t(64) * GCF_DIM * GCF_DIM * sizeof(PRECISION2)));
  PRECISION2 *points = static_cast<PRECISION2*>(std::malloc(NPOINTS * sizeof(PRECISION2)));
  PRECISION2 *actual = static_cast<PRECISION2*>(std::malloc(NPOINTS * sizeof(PRECISION2)));
  PRECISION2 *cpu = static_cast<PRECISION2*>(std::malloc(NPOINTS * sizeof(PRECISION2)));
  if (!base || !gcf || !points || !actual || !cpu) return 1;
  PRECISION2 *image = base + padding;
  initialize_inputs(points, image, gcf);
  PackedInputs packed = {};
  if (!pack_inputs(image, gcf, packed) || !verify_packed(image, gcf, packed)) {
    std::puts("FAIL packed input byte equality"); return 1;
  }
  std::printf("PASS byte-exact layout: %zu image and %u GCF complex values\n", image_elements, 64 * 256 * 256);
  degrid_kernel(actual, points, NPOINTS, packed);
  degridCPU(cpu, points, image, gcf);
  if (std::memcmp(actual, cpu, NPOINTS * sizeof(PRECISION2))) {
    std::puts("FAIL original-layout source CPU byte agreement"); return 1;
  }
  std::puts("PASS original source CPU pipeline: all 80000 components byte-exact, original accumulation order");
  long double worst = 0;
  for (size_t n = 0; n < NPOINTS; ++n) {
    long double r, i;
    mathematical_oracle(points[n], image, gcf, r, i);
    long double er = std::fabs(static_cast<long double>(actual[n].x) - r);
    long double ei = std::fabs(static_cast<long double>(actual[n].y) - i);
    if (er > worst) worst = er;
    if (ei > worst) worst = ei;
    if (!std::isfinite(actual[n].x) || !std::isfinite(actual[n].y) ||
        er > 1e-7L || ei > 1e-7L) {
      std::printf("FAIL mathematical oracle point=%zu real_error=%.9Lg imag_error=%.9Lg\n", n, er, ei);
      return 1;
    }
  }
  std::printf("PASS independent complex-dot oracle: all 80000 components, maximum absolute error %.9Lg, tolerance 1e-7\n", worst);
  // Supplemental edges use full image/GCF dimensions, not benchmark timing.
  PRECISION2 edge_points[] = {{0, 0}, {0.125, 0.875}, {127.875, 128.125},
    {8191.875, 8191.875}, {8192, 8192}, {-0.125, -0.875},
    {8192.125, 127.875}, {128, 8192.875}, {8000, 8000}};
  PRECISION2 edge_actual[9];
  degrid_kernel(edge_actual, edge_points, 9, packed);
  for (size_t n = 0; n < 9; ++n) {
    long double r, i;
    mathematical_oracle(edge_points[n], image, gcf, r, i);
    if (std::fabs(static_cast<long double>(edge_actual[n].x) - r) > 1e-7L ||
        std::fabs(static_cast<long double>(edge_actual[n].y) - i) > 1e-7L) return 1;
  }
  PRECISION2 zero = {0, 0}, threshold = {1e-7, -1e-7};
  if (!native_equal(zero, threshold) ||
      native_equal(zero, {std::nextafter(1e-7, INFINITY), 0}) ||
      native_equal(zero, {0, 1.0}) || native_equal(zero, {NAN, 0})) return 1;
  PRECISION2 saved = packed.gcf[0];
  packed.gcf[0].x += 1;
  if (verify_packed(image, gcf, packed)) return 1;
  packed.gcf[0] = saved;
  // Zero fields still perform every product; there is no cached output path.
  std::memset(packed.gcf, 0, size_t(64) * GCF_DIM * GCF_DIM * sizeof(PRECISION2));
  degrid_kernel(edge_actual, edge_points, 9, packed);
  for (const PRECISION2 &v : edge_actual) if (v.x || v.y) return 1;
  std::puts("PASS edges, clipping, float-derived bin boundaries, native threshold/nonfinite/fault checks, layout-corruption detection and zero GCF");
  std::free(packed.image); std::free(packed.gcf);
  std::free(base); std::free(gcf); std::free(points); std::free(actual); std::free(cpu);
  return 0;
}
