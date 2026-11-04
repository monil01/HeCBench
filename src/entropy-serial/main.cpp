#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void entropy(float *out, const char *val, int height, int width) {
  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      char count[16];
      for (int i = 0; i < 16; i++) count[i] = 0;
      int total = 0;
      for (int dy = -2; dy <= 2; dy++) {
        for (int dx = -2; dx <= 2; dx++) {
          int xx = x + dx;
          int yy = y + dy;
          if (xx >= 0 && yy >= 0 && yy < height && xx < width) {
            count[(int)val[yy * width + xx]]++;
            total++;
          }
        }
      }
      if (total < 1) total = 1;
      float s = 0.0f;
      for (int k = 0; k < 16; k++) {
        if (count[k] != 0) {
          float p = (float)count[k] / (float)total;
          s -= p * log2f(p);
        }
      }
      out[y * width + x] = s;
    }
  }
}

// Original CUDA 16x16 lookup algorithm. Each logical lane owns one histogram
// column; lowering the tile/lane loops does not change its arithmetic.
template<int bsize_x, int bsize_y>
static void entropy_opt(float *out, const char *val, const float *logTable,
                        int height, int width) {
  for (int block_y = 0; block_y < (height+bsize_y-1)/bsize_y; ++block_y) {
    for (int block_x = 0; block_x < (width+bsize_x-1)/bsize_x; ++block_x) {
      int count[16][bsize_y*bsize_x];
      for (int lane_y = 0; lane_y < bsize_y; ++lane_y) {
        for (int lane_x = 0; lane_x < bsize_x; ++lane_x) {
          const int x = lane_x + block_x*bsize_x;
          const int y = lane_y + block_y*bsize_y;
          if (y >= height || x >= width) continue;
          const int idx = lane_y*bsize_x + lane_x;
          for (int k = 0; k < 16; ++k) count[k][idx] = 0;
          char total = 0;
          for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
              const int xx = x+dx, yy = y+dy;
              if (xx >= 0 && yy >= 0 && yy < height && xx < width) {
                count[(int)val[yy*width+xx]][idx]++;
                total++;
              }
            }
          }
          float s = 0.0f;
          for (int k = 0; k < 16; ++k) s -= logTable[count[k][idx]];
          s = s/total + log2f(total);
          out[y*width+x] = s;
        }
      }
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  const int width = std::atoi(argv[1]);
  const int height = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  const int elements = width * height;

  char *input = (char *)std::malloc((size_t)elements * sizeof(char));
  float *output = (float *)std::malloc((size_t)elements * sizeof(float));
  float *output_ref = (float *)std::malloc((size_t)elements * sizeof(float));
  if (!input || !output || !output_ref) return 2;

  std::srand(123);
  for (int i = 0; i < elements; i++) input[i] = (char)(std::rand() % 16);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) entropy(output, input, height, width);
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel (baseline) execution time %f (s)\n",
              (time * 1e-9f) / repeat);

  float logTable[26];
  for (int i = 0; i <= 25; ++i)
    logTable[i] = i <= 1 ? 0 : i*log2f(i);
  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++)
    entropy_opt<16,16>(output, input, logTable, height, width);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel (optimized) execution time %f (s)\n",
              (time * 1e-9f) / repeat);

  entropy(output_ref, input, height, width);
  bool ok = true;
  for (int i = 0; i < elements; i++) {
    if (!std::isfinite(output[i]) || !std::isfinite(output_ref[i]) ||
        fabsf(output[i] - output_ref[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  std::free(input);
  std::free(output);
  std::free(output_ref);
  return ok ? 0 : 1;
}
