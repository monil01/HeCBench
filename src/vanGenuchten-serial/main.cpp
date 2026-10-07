#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "reference.h"

int main(int argc, char *argv[]) {
  if (argc != 5) {
    std::printf("Usage: ./%s <dimX> <dimY> <dimZ> <repeat>\n", argv[0]);
    return 1;
  }

  const int dimX = std::atoi(argv[1]);
  const int dimY = std::atoi(argv[2]);
  const int dimZ = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);
  const int size = dimX * dimY * dimZ;

  double *Ksat = new double[size];
  double *psi = new double[size];
  double *C = new double[size];
  double *theta = new double[size];
  double *K = new double[size];
  double *C_ref = new double[size];
  double *theta_ref = new double[size];
  double *K_ref = new double[size];

  for (int i = 0; i < size; i++) {
    Ksat[i] = 1e-6 + (1.0 - 1e-6) * i / size;
    psi[i] = -100.0 + 101.0 * i / size;
  }

  reference(Ksat, psi, C_ref, theta_ref, K_ref, size);

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; r++) {
    reference(Ksat, psi, C, theta, K, size);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  bool ok = true;
  for (int i = 0; i < size; i++) {
    if (std::fabs(C[i] - C_ref[i]) > 1e-3 ||
        std::fabs(theta[i] - theta_ref[i]) > 1e-3 ||
        std::fabs(K[i] - K_ref[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");

  delete[] Ksat;
  delete[] psi;
  delete[] C;
  delete[] theta;
  delete[] K;
  delete[] C_ref;
  delete[] theta_ref;
  delete[] K_ref;
  return ok ? 0 : 1;
}
