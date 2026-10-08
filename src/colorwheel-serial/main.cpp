#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define RY 15
#define YG 6
#define GC 4
#define CB 11
#define BM 13
#define MR 6
#define MAXCOLS (RY + YG + GC + CB + BM + MR)
typedef unsigned char uchar;

static void setcols(int cw[MAXCOLS][3], int r, int g, int b, int k)
{
  cw[k][0] = r; cw[k][1] = g; cw[k][2] = b;
}

static void computeColor(float fx, float fy, uchar *pix)
{
  int cw[MAXCOLS][3];
  int k = 0;
  for (int i = 0; i < RY; i++) setcols(cw, 255, 255 * i / RY, 0, k++);
  for (int i = 0; i < YG; i++) setcols(cw, 255 - 255 * i / YG, 255, 0, k++);
  for (int i = 0; i < GC; i++) setcols(cw, 0, 255, 255 * i / GC, k++);
  for (int i = 0; i < CB; i++) setcols(cw, 0, 255 - 255 * i / CB, 255, k++);
  for (int i = 0; i < BM; i++) setcols(cw, 255 * i / BM, 0, 255, k++);
  for (int i = 0; i < MR; i++) setcols(cw, 255, 0, 255 - 255 * i / MR, k++);

  float rad = std::sqrt(fx * fx + fy * fy);
  float a = std::atan2(-fy, -fx) / (float)M_PI;
  float fk = (a + 1.0f) * 0.5f * (MAXCOLS - 1);
  int k0 = (int)fk;
  int k1 = (k0 + 1) % MAXCOLS;
  float f = fk - k0;
  for (int b = 0; b < 3; b++) {
    float col0 = cw[k0][b] / 255.0f;
    float col1 = cw[k1][b] / 255.0f;
    float col = (1.0f - f) * col0 + f * col1;
    if (rad <= 1.0f) col = 1.0f - rad * (1.0f - col);
    else col *= 0.75f;
    pix[2 - b] = (uchar)(255.0f * col);
  }
}

static void fill_image(float truerange, int size, uchar *pix)
{
  float range = 1.04f * truerange;
  int half_size = size / 2;
  std::memset(pix, 0, (size_t)size * size * 3);
  for (int y = 0; y < size; y++) {
    for (int x = 0; x < size; x++) {
      float fx = (float)x / (float)half_size * range - range;
      float fy = (float)y / (float)half_size * range - range;
      if (x == half_size || y == half_size) continue;
      computeColor(fx / truerange, fy / truerange, pix + ((size_t)y * size + x) * 3);
    }
  }
}

int main(int argc, char **argv)
{
  if (argc != 4) {
    std::printf("Usage: %s <range> <size> <repeat>\n", argv[0]);
    return 1;
  }
  float truerange = (float)std::atof(argv[1]);
  int size = std::atoi(argv[2]);
  int repeat = std::atoi(argv[3]);
  if (truerange == 0.0f || size <= 1 || repeat <= 0) return 1;

  size_t imgSize = (size_t)size * size * 3;
  uchar *pix = (uchar *)std::malloc(imgSize);
  uchar *res = (uchar *)std::malloc(imgSize);
  if (!pix || !res) return 1;
  fill_image(truerange, size, pix);

  std::printf("Start execution on a device\n");
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) fill_image(truerange, size, res);
  auto end = std::chrono::steady_clock::now();
  long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time : %f (ms)\n", ns * 1e-6f / repeat);

  int fail = 0, max_error = 0;
  for (size_t i = 0; i < imgSize; i++) {
    int e = std::abs((int)res[i] - (int)pix[i]);
    if (e > 1) {
      fail = 1;
      if (e > max_error) max_error = e;
    }
  }
  if (fail) std::printf("Verification failed. Maximum error between host and device results: %d\n", max_error);
  else std::printf("PASS\n");
  std::free(pix); std::free(res);
  return fail ? 1 : 0;
}
