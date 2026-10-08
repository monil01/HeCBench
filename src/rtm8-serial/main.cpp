#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static inline int index3(int x, int y, int z, int nx, int ny)
{
  return x + y * nx + z * nx * ny;
}

static void rtm8_step(int nx, int ny, int nz,
                      const std::vector<float> &vsq,
                      const std::vector<float> &current_s,
                      const std::vector<float> &current_r,
                      std::vector<float> &next_s,
                      std::vector<float> &next_r,
                      std::vector<float> &image,
                      const float a[5])
{
  for (int z = 4; z < nz - 4; ++z) {
    for (int y = 4; y < ny - 4; ++y) {
      for (int x = 4; x < nx - 4; ++x) {
        int c = index3(x, y, z, nx, ny);
        float div =
          a[0] * current_s[c] +
          a[1] * (current_s[index3(x+1,y,z,nx,ny)] + current_s[index3(x-1,y,z,nx,ny)] +
                  current_s[index3(x,y+1,z,nx,ny)] + current_s[index3(x,y-1,z,nx,ny)] +
                  current_s[index3(x,y,z+1,nx,ny)] + current_s[index3(x,y,z-1,nx,ny)]) +
          a[2] * (current_s[index3(x+2,y,z,nx,ny)] + current_s[index3(x-2,y,z,nx,ny)] +
                  current_s[index3(x,y+2,z,nx,ny)] + current_s[index3(x,y-2,z,nx,ny)] +
                  current_s[index3(x,y,z+2,nx,ny)] + current_s[index3(x,y,z-2,nx,ny)]) +
          a[3] * (current_s[index3(x+3,y,z,nx,ny)] + current_s[index3(x-3,y,z,nx,ny)] +
                  current_s[index3(x,y+3,z,nx,ny)] + current_s[index3(x,y-3,z,nx,ny)] +
                  current_s[index3(x,y,z+3,nx,ny)] + current_s[index3(x,y,z-3,nx,ny)]) +
          a[4] * (current_s[index3(x+4,y,z,nx,ny)] + current_s[index3(x-4,y,z,nx,ny)] +
                  current_s[index3(x,y+4,z,nx,ny)] + current_s[index3(x,y-4,z,nx,ny)] +
                  current_s[index3(x,y,z+4,nx,ny)] + current_s[index3(x,y,z-4,nx,ny)]);
        next_s[c] = 2.f * current_s[c] - next_s[c] + vsq[c] * div;

        div =
          a[0] * current_r[c] +
          a[1] * (current_r[index3(x+1,y,z,nx,ny)] + current_r[index3(x-1,y,z,nx,ny)] +
                  current_r[index3(x,y+1,z,nx,ny)] + current_r[index3(x,y-1,z,nx,ny)] +
                  current_r[index3(x,y,z+1,nx,ny)] + current_r[index3(x,y,z-1,nx,ny)]) +
          a[2] * (current_r[index3(x+2,y,z,nx,ny)] + current_r[index3(x-2,y,z,nx,ny)] +
                  current_r[index3(x,y+2,z,nx,ny)] + current_r[index3(x,y-2,z,nx,ny)] +
                  current_r[index3(x,y,z+2,nx,ny)] + current_r[index3(x,y,z-2,nx,ny)]) +
          a[3] * (current_r[index3(x+3,y,z,nx,ny)] + current_r[index3(x-3,y,z,nx,ny)] +
                  current_r[index3(x,y+3,z,nx,ny)] + current_r[index3(x,y-3,z,nx,ny)] +
                  current_r[index3(x,y,z+3,nx,ny)] + current_r[index3(x,y,z-3,nx,ny)]) +
          a[4] * (current_r[index3(x+4,y,z,nx,ny)] + current_r[index3(x-4,y,z,nx,ny)] +
                  current_r[index3(x,y+4,z,nx,ny)] + current_r[index3(x,y-4,z,nx,ny)] +
                  current_r[index3(x,y,z+4,nx,ny)] + current_r[index3(x,y,z-4,nx,ny)]);
        next_r[c] = 2.f * current_r[c] - next_r[c] + vsq[c] * div;
        image[c] = next_s[c] * next_r[c];
      }
    }
  }
}

int main(int argc, char **argv)
{
  if (argc < 2 || argc > 5) {
    std::printf("Usage: %s <repeat> [nx ny nz]\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  int nx = argc >= 5 ? std::atoi(argv[2]) : 64;
  int ny = argc >= 5 ? std::atoi(argv[3]) : 48;
  int nz = argc >= 5 ? std::atoi(argv[4]) : 40;
  if (repeat <= 0 || nx <= 8 || ny <= 8 || nz <= 8) return 1;

  int n = nx * ny * nz;
  std::vector<float> vsq(n, 1.f), next_s(n, 0.f), current_s(n, 1.f);
  std::vector<float> next_r(n, 0.f), current_r(n, 1.f), image(n, 0.5f);
  float a[5] = {-1.f/560.f, 8.f/315.f, -0.2f, 1.6f, -1435.f/504.f};

  auto start = std::chrono::steady_clock::now();
  for (int t = 0; t < repeat; ++t) {
    rtm8_step(nx, ny, nz, vsq, current_s, current_r, next_s, next_r, image, a);
  }
  auto end = std::chrono::steady_clock::now();
  double dt = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() * 1e-9;

  double maxerr = 0.0;
  for (int z = 4; z < nz - 4; ++z)
    for (int y = 4; y < ny - 4; ++y)
      for (int x = 4; x < nx - 4; ++x)
        maxerr = std::fmax(maxerr, std::fabs(image[index3(x,y,z,nx,ny)] - image[index3(4,4,4,nx,ny)]));

  std::printf("memory (MB) = %lf\n", n * sizeof(float) * 6 / 1e6);
  std::printf("%s\n", maxerr < 1e-5 ? "PASS" : "FAIL");
  std::printf("dt = %lf (sec)\n", dt);
  std::printf("average kernel execution time = %lf (s)\n", dt / repeat);
  return maxerr < 1e-5 ? 0 : 2;
}
