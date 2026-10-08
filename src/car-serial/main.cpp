#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

struct Params {
  int output_dim_b;
  int output_dim_c;
  int output_dim_h;
  int output_dim_w;
  int kernel_size;
  int image_w;
  int image_h;
};

#define IMG(b, c, y, x) img[(b)*dim_c * img_w * img_h + (c)*img_w * img_h + (y)*img_w + (x)]
#define OFFH(b, c, y, x) offsets_h[(b)*k_size * k_size * dim_w * dim_h + (c)*(dim_w * dim_h) + (y)*dim_w + (x)]
#define OFFV(b, c, y, x) offsets_v[(b)*k_size * k_size * dim_w * dim_h + (c)*(dim_w * dim_h) + (y)*dim_w + (x)]
#define KER(b, c, y, x) kernels[(b)*k_size * k_size * dim_w * dim_h + (c)*(dim_w * dim_h) + (y)*dim_w + (x)]
#define OUT(b, c, y, x) output[(b)*dim_c * dim_w * dim_h + (c)*dim_w * dim_h + (y)*dim_w + (x)]

static double lcg_random_double(unsigned long long *seed) {
  const unsigned long long a = 2806196910506780709ULL;
  const unsigned long long c = 1ULL;
  *seed = a * (*seed) + c;
  return (double)(*seed >> 1) / 9223372036854775808.0;
}

static void car(const float *img, const float *kernels, const float *offsets_h,
                const float *offsets_v, float *output, const Params p,
                const int offset_unit, const int padding) {
  const int dim_b = p.output_dim_b;
  const int dim_c = p.output_dim_c;
  const int dim_h = p.output_dim_h;
  const int dim_w = p.output_dim_w;
  const int kernels_size = p.kernel_size;
  const int img_w = p.image_w;
  const int img_h = p.image_h;
  const int k_size = (int)sqrtf((float)kernels_size);
  const int w = img_w - 2 * padding;
  const int h = img_h - 2 * padding;

  for (int idb = 0; idb < dim_b; idb++)
    for (int idc = 0; idc < dim_c; idc++)
      for (int idy = 0; idy < dim_h; idy++)
        for (int idx = 0; idx < dim_w; idx++) {
          float result = 0.0f;
          for (int k_y = 0; k_y < k_size; ++k_y) {
            for (int k_x = 0; k_x < k_size; ++k_x) {
              const float offset_h = OFFH(idb, k_size * k_y + k_x, idy, idx) * offset_unit;
              const float offset_v = OFFV(idb, k_size * k_y + k_x, idy, idx) * offset_unit;
              const float p_x = (float)(idx + 0.5f) / dim_w * w + k_x + offset_h - 0.5f;
              const float p_y = (float)(idy + 0.5f) / dim_h * h + k_y + offset_v - 0.5f;
              const float alpha = p_x - floorf(p_x);
              const float beta = p_y - floorf(p_y);
              const int x_l = std::max(std::min((int)floorf(p_x), w + 2 * padding - 1), 0);
              const int x_r = std::max(std::min(x_l + 1, w + 2 * padding - 1), 0);
              const int y_t = std::max(std::min((int)floorf(p_y), h + 2 * padding - 1), 0);
              const int y_b = std::max(std::min(y_t + 1, h + 2 * padding - 1), 0);
              float val = (1.0f - alpha) * (1.0f - beta) * IMG(idb, idc, y_t, x_l);
              val += alpha * (1.0f - beta) * IMG(idb, idc, y_t, x_r);
              val += (1.0f - alpha) * beta * IMG(idb, idc, y_b, x_l);
              val += alpha * beta * IMG(idb, idc, y_b, x_r);
              result += val * KER(idb, k_size * k_y + k_x, idy, idx);
            }
          }
          OUT(idb, idc, idy, idx) = result;
        }
}

int main(int argc, char *argv[]) {
  if (argc != 2 && argc != 8) {
    std::printf("Usage: %s <repeat> [B C H W image_w image_h]\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);
  Params p = {4, 3, 32, 32, 9, 64, 64};
  if (argc == 8) {
    p.output_dim_b = std::atoi(argv[2]);
    p.output_dim_c = std::atoi(argv[3]);
    p.output_dim_h = std::atoi(argv[4]);
    p.output_dim_w = std::atoi(argv[5]);
    p.image_w = std::atoi(argv[6]);
    p.image_h = std::atoi(argv[7]);
  }
  const int dim_b = p.output_dim_b;
  const int dim_c = p.output_dim_c;
  const int dim_h = p.output_dim_h;
  const int dim_w = p.output_dim_w;
  const int kernels_size = p.kernel_size;
  const int img_w = p.image_w;
  const int img_h = p.image_h;
  const int padding = 1;

  size_t image_size = (size_t)dim_b * dim_c * img_w * img_h;
  size_t offset_size = (size_t)dim_b * kernels_size * dim_w * dim_h;
  size_t output_size = (size_t)dim_b * dim_c * dim_w * dim_h;
  float *img = (float *)std::malloc(image_size * sizeof(float));
  float *offsets_h = (float *)std::malloc(offset_size * sizeof(float));
  float *offsets_v = (float *)std::malloc(offset_size * sizeof(float));
  float *kernel = (float *)std::malloc(offset_size * sizeof(float));
  float *output = (float *)std::malloc(output_size * sizeof(float));
  float *output_ref = (float *)std::malloc(output_size * sizeof(float));
  if (!img || !offsets_h || !offsets_v || !kernel || !output || !output_ref) return 2;

  unsigned long long seed = 123;
  for (size_t i = 0; i < image_size; i++) img[i] = (unsigned char)(256 * lcg_random_double(&seed));
  for (size_t i = 0; i < offset_size; i++) {
    kernel[i] = (unsigned char)(256 * lcg_random_double(&seed));
    offsets_h[i] = (float)lcg_random_double(&seed);
    offsets_v[i] = (float)lcg_random_double(&seed);
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) car(img, kernel, offsets_h, offsets_v, output, p, 1, padding);
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time %f (s)\n", time * 1e-9f / repeat);

  car(img, kernel, offsets_h, offsets_v, output_ref, p, 1, padding);
  float rmse = 0.0f;
  for (size_t i = 0; i < output_size; i++) rmse += (output_ref[i] - output[i]) * (output_ref[i] - output[i]);
  rmse = sqrtf(rmse / output_size);
  std::printf("RMSE: %f\n", rmse);
  std::printf("%s\n", rmse < 1e-5f ? "PASS" : "FAIL");

  std::free(img);
  std::free(offsets_h);
  std::free(offsets_v);
  std::free(kernel);
  std::free(output);
  std::free(output_ref);
  return rmse < 1e-5f ? 0 : 1;
}
