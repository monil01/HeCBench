#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void asmooth_reference(int lx, int ly, int threshold, int max_rad,
                              float *img, int *box, float *norm, float *out) {
  for (int x = 0; x < lx; x++) {
    for (int y = 0; y < ly; y++) {
      float sum = 0.0f;
      int s = 1;
      int q = 1;
      int ksum = 0;

      while (sum < threshold && q < max_rad) {
        s = q;
        sum = 0.0f;
        ksum = 0;

        for (int i = -s; i <= s; i++) {
          for (int j = -s; j <= s; j++) {
            if (x - s >= 0 && x + s < lx && y - s >= 0 && y + s < ly) {
              sum += img[(x + i) * ly + y + j];
              ksum++;
            }
          }
        }
        q++;
      }

      box[x * ly + y] = s;

      for (int i = -s; i <= s; i++) {
        for (int j = -s; j <= s; j++) {
          if (x - s >= 0 && x + s < lx && y - s >= 0 && y + s < ly &&
              ksum != 0) {
            norm[(x + i) * ly + y + j] += 1.0f / (float)ksum;
          }
        }
      }
    }
  }

  for (int x = 0; x < lx; x++) {
    for (int y = 0; y < ly; y++) {
      if (norm[x * ly + y] != 0.0f) {
        img[x * ly + y] /= norm[x * ly + y];
      }
    }
  }

  for (int x = 0; x < lx; x++) {
    for (int y = 0; y < ly; y++) {
      const int s = box[x * ly + y];
      float sum = 0.0f;
      int ksum = 0;

      for (int i = -s; i <= s; i++) {
        for (int j = -s; j <= s; j++) {
          if (x - s >= 0 && x + s < lx && y - s >= 0 && y + s < ly) {
            sum += img[(x + i) * ly + y + j];
            ksum++;
          }
        }
      }
      if (ksum != 0) {
        out[x * ly + y] = sum / (float)ksum;
      }
    }
  }
}

static bool verify(int size, int max_rad, const float *norm,
                   const float *expected_norm, const float *out,
                   const float *expected_out, const int *box,
                   const int *expected_box) {
  bool ok = true;
  int counts[10] = {0};
  for (int i = 0; i < size; i++) {
    if (std::fabs(norm[i] - expected_norm[i]) > 1e-3f) {
      std::printf("norm: %d %f %f\n", i, norm[i], expected_norm[i]);
      ok = false;
      break;
    }
    if (std::fabs(out[i] - expected_out[i]) > 1e-3f) {
      std::printf("out: %d %f %f\n", i, out[i], expected_out[i]);
      ok = false;
      break;
    }
    if (box[i] != expected_box[i]) {
      std::printf("box: %d %d %d\n", i, box[i], expected_box[i]);
      ok = false;
      break;
    }
    for (int j = 0; j < max_rad && j < 10; j++) {
      if (box[i] == j) {
        counts[j]++;
        break;
      }
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  if (ok) {
    std::printf("Distribution of box sizes:\n");
    for (int j = 1; j < max_rad && j < 10; j++) {
      std::printf("size=%d: %f\n", j, (float)counts[j] / size);
    }
  }
  return ok;
}

int main(int argc, char **argv) {
  if (argc != 5) {
    std::printf("./%s <image dimension> <threshold> <max box size> <iterations>\n",
                argv[0]);
    return 1;
  }

  const int lx = std::atoi(argv[1]);
  const int ly = lx;
  const int size = lx * ly;
  const int threshold = std::atoi(argv[2]);
  const int max_rad = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);

  std::vector<float> original(size);
  std::vector<float> img(size);
  std::vector<float> expected_img(size);
  std::vector<float> norm(size);
  std::vector<float> expected_norm(size);
  std::vector<int> box(size);
  std::vector<int> expected_box(size);
  std::vector<float> out(size);
  std::vector<float> expected_out(size);

  std::srand(123);
  for (int i = 0; i < size; i++) {
    original[i] = (float)(std::rand() % 256);
  }

  double time_ns = 0.0;
  for (int r = 0; r < repeat; r++) {
    img = original;
    std::fill(norm.begin(), norm.end(), 0.0f);
    std::fill(box.begin(), box.end(), 0);
    std::fill(out.begin(), out.end(), 0.0f);

    const auto start = std::chrono::steady_clock::now();
    asmooth_reference(lx, ly, threshold, max_rad, img.data(), box.data(),
                      norm.data(), out.data());
    const auto end = std::chrono::steady_clock::now();
    time_ns +=
        (double)std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  std::printf("Average filtering time %lf (s)\n", (time_ns * 1e-9) / repeat);

  expected_img = original;
  std::fill(expected_norm.begin(), expected_norm.end(), 0.0f);
  std::fill(expected_box.begin(), expected_box.end(), 0);
  std::fill(expected_out.begin(), expected_out.end(), 0.0f);
  asmooth_reference(lx, ly, threshold, max_rad, expected_img.data(),
                    expected_box.data(), expected_norm.data(),
                    expected_out.data());

  return verify(size, max_rad, norm.data(), expected_norm.data(), out.data(),
                expected_out.data(), box.data(), expected_box.data())
             ? 0
             : 1;
}
