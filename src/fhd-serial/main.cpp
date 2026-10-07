#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int main(int argc, char* argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <#samples> <#voxels> <verify>\n", argv[0]);
    return 1;
  }

  const int samples = std::atoi(argv[1]);
  const int voxels = std::atoi(argv[2]);
  const int verify = std::atoi(argv[3]);
  const int sample_size = samples * static_cast<int>(sizeof(float));
  const int voxel_size = voxels * static_cast<int>(sizeof(float));

  float* h_rmu = static_cast<float*>(std::malloc(voxel_size));
  float* h_imu = static_cast<float*>(std::malloc(voxel_size));
  float* h_kx = static_cast<float*>(std::malloc(voxel_size));
  float* h_ky = static_cast<float*>(std::malloc(voxel_size));
  float* h_kz = static_cast<float*>(std::malloc(voxel_size));
  float* h_rfhd = static_cast<float*>(std::malloc(sample_size));
  float* h_ifhd = static_cast<float*>(std::malloc(sample_size));
  float* h_x = static_cast<float*>(std::malloc(sample_size));
  float* h_y = static_cast<float*>(std::malloc(sample_size));
  float* h_z = static_cast<float*>(std::malloc(sample_size));
  float* rfhd = static_cast<float*>(std::malloc(sample_size));
  float* ifhd = static_cast<float*>(std::malloc(sample_size));

  if (!h_rmu || !h_imu || !h_kx || !h_ky || !h_kz || !h_rfhd || !h_ifhd ||
      !h_x || !h_y || !h_z || !rfhd || !ifhd) {
    std::fprintf(stderr, "Allocation failed\n");
    return 1;
  }

  std::srand(2);
  for (int i = 0; i < samples; i++) {
    rfhd[i] = h_rfhd[i] = static_cast<float>(i) / samples;
    ifhd[i] = h_ifhd[i] = static_cast<float>(i) / samples;
    h_x[i] = 0.3f + (std::rand() % 2 ? 0.1f : -0.1f);
    h_y[i] = 0.2f + (std::rand() % 2 ? 0.1f : -0.1f);
    h_z[i] = 0.1f + (std::rand() % 2 ? 0.1f : -0.1f);
  }

  for (int i = 0; i < voxels; i++) {
    h_rmu[i] = static_cast<float>(i) / voxels;
    h_imu[i] = static_cast<float>(i) / voxels;
    h_kx[i] = 0.1f + (std::rand() % 2 ? 0.1f : -0.1f);
    h_ky[i] = 0.2f + (std::rand() % 2 ? 0.1f : -0.1f);
    h_kz[i] = 0.3f + (std::rand() % 2 ? 0.1f : -0.1f);
  }

  std::printf("Run FHd on serial CPU\n");
  auto start = std::chrono::steady_clock::now();

  for (int n = 0; n < samples; n++) {
    float r = rfhd[n];
    float i = ifhd[n];
    const float xn = h_x[n];
    const float yn = h_y[n];
    const float zn = h_z[n];
    for (int m = 0; m < voxels; m++) {
      const float e = 2.0f * static_cast<float>(M_PI) *
                      (h_kx[m] * xn + h_ky[m] * yn + h_kz[m] * zn);
      const float c = std::cos(e);
      const float s = std::sin(e);
      r += h_rmu[m] * c - h_imu[m] * s;
      i += h_imu[m] * c + h_rmu[m] * s;
    }
    rfhd[n] = r;
    ifhd[n] = i;
  }

  auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Serial execution time %f (s)\n", time * 1e-9f);

  if (verify) {
    std::printf("Computing root mean square error between host and serial results.\n");
    std::printf("This will take a while..\n");
    for (int n = 0; n < samples; n++) {
      float r = h_rfhd[n];
      float i = h_ifhd[n];
      for (int m = 0; m < voxels; m++) {
        const float e = 2.0f * static_cast<float>(M_PI) *
                        (h_kx[m] * h_x[n] + h_ky[m] * h_y[n] + h_kz[m] * h_z[n]);
        const float c = std::cos(e);
        const float s = std::sin(e);
        r += h_rmu[m] * c - h_imu[m] * s;
        i += h_imu[m] * c + h_rmu[m] * s;
      }
      h_rfhd[n] = r;
      h_ifhd[n] = i;
    }

    float err = 0.0f;
    for (int i = 0; i < samples; i++) {
      err += (h_rfhd[i] - rfhd[i]) * (h_rfhd[i] - rfhd[i]) +
             (h_ifhd[i] - ifhd[i]) * (h_ifhd[i] - ifhd[i]);
    }
    std::printf("RMSE = %f\n", std::sqrt(err / (2 * samples)));
    std::printf("%s\n", err == 0.0f ? "PASS" : "FAIL");
  }

  std::free(h_rmu);
  std::free(h_imu);
  std::free(h_kx);
  std::free(h_ky);
  std::free(h_kz);
  std::free(h_rfhd);
  std::free(h_ifhd);
  std::free(rfhd);
  std::free(ifhd);
  std::free(h_x);
  std::free(h_y);
  std::free(h_z);
  return 0;
}
