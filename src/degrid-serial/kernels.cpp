#include <chrono>
#include <cstring>

struct PackedInputs {
  PRECISION2 *image;
  PRECISION2 *gcf;
};

// Immutable input copies, prepared like source host/device copies before
// timing. Only storage layout changes, never product or accumulation order.
static bool pack_inputs(const PRECISION2 *img, const PRECISION2 *gcf,
                        PackedInputs &packed) {
  packed.image = static_cast<PRECISION2*>(std::malloc(sizeof(PRECISION2) * IMG_SIZE * IMG_SIZE));
  packed.gcf = static_cast<PRECISION2*>(std::malloc(sizeof(PRECISION2) * GCF_GRID * GCF_GRID * GCF_DIM * GCF_DIM));
  if (!packed.image || !packed.gcf) {
    std::free(packed.image); std::free(packed.gcf);
    packed.image = nullptr; packed.gcf = nullptr;
    return false;
  }
  for (size_t x = 0; x < IMG_SIZE; ++x)
    for (size_t y = 0; y < IMG_SIZE; ++y)
      std::memcpy(packed.image + x * IMG_SIZE + y,
                  img + x + IMG_SIZE * y, sizeof(PRECISION2));
  for (size_t cell = 0; cell < GCF_GRID * GCF_GRID; ++cell)
    for (size_t a = 0; a < GCF_DIM; ++a)
      for (size_t b = 0; b < GCF_DIM; ++b)
        std::memcpy(packed.gcf + cell * GCF_DIM * GCF_DIM + a * GCF_DIM + b,
                    gcf + cell * GCF_DIM * GCF_DIM + a + GCF_DIM * b, sizeof(PRECISION2));
  return true;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static bool verify_packed(const PRECISION2 *img, const PRECISION2 *gcf,
                          const PackedInputs &packed) {
  // Verify every value after packing, in a separate traversal.
  for (size_t y = 0; y < IMG_SIZE; ++y)
    for (size_t x = 0; x < IMG_SIZE; ++x)
      if (std::memcmp(img + x + IMG_SIZE * y,
                      packed.image + x * IMG_SIZE + y, sizeof(PRECISION2))) return false;
  for (size_t cell = 0; cell < GCF_GRID * GCF_GRID; ++cell)
    for (size_t b = 0; b < GCF_DIM; ++b)
      for (size_t a = 0; a < GCF_DIM; ++a)
        if (std::memcmp(gcf + cell * GCF_DIM * GCF_DIM + a + GCF_DIM * b,
                        packed.gcf + cell * GCF_DIM * GCF_DIM + a * GCF_DIM + b,
                        sizeof(PRECISION2))) return false;
  return true;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void degrid_kernel(PRECISION2 *out, const PRECISION2 *in, size_t npts,
                          const PackedInputs &packed) {
  for (size_t n = 0; n < npts; ++n) {
    int sub_x = floorf(GCF_GRID * (in[n].x - floorf(in[n].x)));
    int sub_y = floorf(GCF_GRID * (in[n].y - floorf(in[n].y)));
    int main_x = floor(in[n].x);
    int main_y = floor(in[n].y);
    PRECISION sum_r = 0.0, sum_i = 0.0;
    for (int a = -GCF_DIM / 2; a < GCF_DIM / 2; ++a)
      for (int b = -GCF_DIM / 2; b < GCF_DIM / 2; ++b) {
        if (main_x + a >= 0 && main_y + b >= 0 &&
            main_x + a < IMG_SIZE && main_y + b < IMG_SIZE) {
          size_t image_index = size_t(main_x + a) * IMG_SIZE + main_y + b;
          size_t gcf_index = size_t(GCF_GRID * sub_y + sub_x) * GCF_DIM * GCF_DIM +
                             size_t(a + GCF_DIM / 2) * GCF_DIM + b + GCF_DIM / 2;
          PRECISION r1 = packed.image[image_index].x;
          PRECISION i1 = packed.image[image_index].y;
          PRECISION r2 = packed.gcf[gcf_index].x;
          PRECISION i2 = packed.gcf[gcf_index].y;
          sum_r += r1 * r2 - i1 * i2;
          sum_i += r1 * i2 + r2 * i1;
        }
      }
    out[n].x = sum_r;
    out[n].y = sum_i;
  }
}

static bool degridSerial(PRECISION2 *out, const PRECISION2 *in,
                          const PRECISION2 *img, const PRECISION2 *gcf) {
  PackedInputs packed = {};
  if (!pack_inputs(img, gcf, packed)) return false;
  if (!verify_packed(img, gcf, packed)) {
    std::free(packed.image); std::free(packed.gcf);
    return false;
  }
  auto start = std::chrono::steady_clock::now();
  for (int repetition = 0; repetition < REPEAT; ++repetition)
    degrid_kernel(out, in, NPOINTS, packed);
  auto end = std::chrono::steady_clock::now();
  double seconds = std::chrono::duration<double>(end - start).count() / REPEAT;
  std::cout << "Average kernel execution time " << seconds << " (s)\n";
  std::free(packed.image); std::free(packed.gcf);
  return true;
}
