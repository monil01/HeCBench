#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef float Real;

static inline int idx(int x, int y, int z, int nx, int ny, int nz)
{
  return z + nz * (y + ny * x);
}

static inline int sidx(int x, int y, int z, int dir, int nx, int ny, int nz)
{
  return z + nz * (y + ny * (x + nx * dir));
}

static void stencil3d_serial(const Real *psi, Real *npsi,
                             const Real *sigmaX, const Real *sigmaY,
                             const Real *sigmaZ, int nx, int ny, int nz)
{
  for (int x = 1; x < nx - 1; ++x) {
    for (int y = 1; y < ny - 1; ++y) {
      for (int z = 1; z < nz - 1; ++z) {
        Real dV = 0.f;
        Real xd = -psi[idx(x-1,y,z,nx,ny,nz)] + psi[idx(x,y,z,nx,ny,nz)];
        Real yd = (-psi[idx(x-1,y-1,z,nx,ny,nz)] + psi[idx(x-1,y+1,z,nx,ny,nz)]
                 - psi[idx(x,y-1,z,nx,ny,nz)] + psi[idx(x,y+1,z,nx,ny,nz)]) / 4.f;
        Real zd = (-psi[idx(x-1,y,z-1,nx,ny,nz)] + psi[idx(x-1,y,z+1,nx,ny,nz)]
                 - psi[idx(x,y,z-1,nx,ny,nz)] + psi[idx(x,y,z+1,nx,ny,nz)]) / 4.f;
        dV -= sigmaX[sidx(x,y,z,0,nx,ny,nz)] * xd +
              sigmaX[sidx(x,y,z,1,nx,ny,nz)] * yd +
              sigmaX[sidx(x,y,z,2,nx,ny,nz)] * zd;

        xd = (-psi[idx(x-1,y,z,nx,ny,nz)] - psi[idx(x-1,y+1,z,nx,ny,nz)]
            + psi[idx(x+1,y,z,nx,ny,nz)] + psi[idx(x+1,y+1,z,nx,ny,nz)]) / 4.f;
        yd = -psi[idx(x,y,z,nx,ny,nz)] + psi[idx(x,y+1,z,nx,ny,nz)];
        zd = (-psi[idx(x,y,z-1,nx,ny,nz)] + psi[idx(x,y,z+1,nx,ny,nz)]
            - psi[idx(x,y+1,z-1,nx,ny,nz)] + psi[idx(x,y+1,z+1,nx,ny,nz)]) / 4.f;
        dV += sigmaY[sidx(x,y+1,z,0,nx,ny,nz)] * xd +
              sigmaY[sidx(x,y+1,z,1,nx,ny,nz)] * yd +
              sigmaY[sidx(x,y+1,z,2,nx,ny,nz)] * zd;

        xd = (-psi[idx(x-1,y-1,z,nx,ny,nz)] - psi[idx(x-1,y,z,nx,ny,nz)]
            + psi[idx(x+1,y-1,z,nx,ny,nz)] + psi[idx(x+1,y,z,nx,ny,nz)]) / 4.f;
        yd = -psi[idx(x,y-1,z,nx,ny,nz)] + psi[idx(x,y,z,nx,ny,nz)];
        zd = (-psi[idx(x,y-1,z-1,nx,ny,nz)] + psi[idx(x,y-1,z+1,nx,ny,nz)]
            - psi[idx(x,y,z-1,nx,ny,nz)] + psi[idx(x,y,z+1,nx,ny,nz)]) / 4.f;
        dV -= sigmaY[sidx(x,y,z,0,nx,ny,nz)] * xd +
              sigmaY[sidx(x,y,z,1,nx,ny,nz)] * yd +
              sigmaY[sidx(x,y,z,2,nx,ny,nz)] * zd;

        xd = (-psi[idx(x-1,y,z,nx,ny,nz)] - psi[idx(x-1,y,z+1,nx,ny,nz)]
            + psi[idx(x+1,y,z,nx,ny,nz)] + psi[idx(x+1,y,z+1,nx,ny,nz)]) / 4.f;
        yd = (-psi[idx(x,y-1,z,nx,ny,nz)] - psi[idx(x,y-1,z+1,nx,ny,nz)]
            + psi[idx(x,y+1,z,nx,ny,nz)] + psi[idx(x,y+1,z+1,nx,ny,nz)]) / 4.f;
        zd = -psi[idx(x,y,z,nx,ny,nz)] + psi[idx(x,y,z+1,nx,ny,nz)];
        dV += sigmaZ[sidx(x,y,z+1,0,nx,ny,nz)] * xd +
              sigmaZ[sidx(x,y,z+1,1,nx,ny,nz)] * yd +
              sigmaZ[sidx(x,y,z+1,2,nx,ny,nz)] * zd;

        xd = (-psi[idx(x-1,y,z-1,nx,ny,nz)] - psi[idx(x-1,y,z,nx,ny,nz)]
            + psi[idx(x+1,y,z-1,nx,ny,nz)] + psi[idx(x+1,y,z,nx,ny,nz)]) / 4.f;
        yd = (-psi[idx(x,y-1,z-1,nx,ny,nz)] - psi[idx(x,y-1,z,nx,ny,nz)]
            + psi[idx(x,y+1,z-1,nx,ny,nz)] + psi[idx(x,y+1,z,nx,ny,nz)]) / 4.f;
        zd = -psi[idx(x,y,z-1,nx,ny,nz)] + psi[idx(x,y,z,nx,ny,nz)];
        dV -= sigmaZ[sidx(x,y,z,0,nx,ny,nz)] * xd +
              sigmaZ[sidx(x,y,z,1,nx,ny,nz)] * yd +
              sigmaZ[sidx(x,y,z,2,nx,ny,nz)] * zd;

        xd = -psi[idx(x,y,z,nx,ny,nz)] + psi[idx(x+1,y,z,nx,ny,nz)];
        yd = (-psi[idx(x,y-1,z,nx,ny,nz)] + psi[idx(x,y+1,z,nx,ny,nz)]
            - psi[idx(x+1,y-1,z,nx,ny,nz)] + psi[idx(x+1,y+1,z,nx,ny,nz)]) / 4.f;
        zd = (-psi[idx(x,y,z-1,nx,ny,nz)] + psi[idx(x,y,z+1,nx,ny,nz)]
            - psi[idx(x+1,y,z-1,nx,ny,nz)] + psi[idx(x+1,y,z+1,nx,ny,nz)]) / 4.f;
        dV += sigmaX[sidx(x+1,y,z,0,nx,ny,nz)] * xd +
              sigmaX[sidx(x+1,y,z,1,nx,ny,nz)] * yd +
              sigmaX[sidx(x+1,y,z,2,nx,ny,nz)] * zd;

        npsi[idx(x,y,z,nx,ny,nz)] = dV;
      }
    }
  }
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <grid dimension> <repeat>\n", argv[0]);
    return 1;
  }
  const int size = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (size < 3 || repeat <= 0) return 1;
  const int nx = size, ny = size, nz = size;
  const int vol = nx * ny * nz;
  std::printf("Grid dimension: nx=%d ny=%d nz=%d\n", nx, ny, nz);

  Real *psi = (Real*)std::malloc(sizeof(Real) * vol);
  Real *sigma = (Real*)std::malloc(sizeof(Real) * vol * 9);
  Real *npsi = (Real*)std::malloc(sizeof(Real) * vol);
  if (!psi || !sigma || !npsi) return 2;
  for (int i = 0; i < vol; ++i) psi[i] = (Real)(i % 19);
  for (int i = 0; i < vol * 9; ++i) sigma[i] = (Real)(i % 19);
  std::memset(npsi, 0, sizeof(Real) * vol);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i)
    stencil3d_serial(psi, npsi, sigma, sigma + 3 * vol, sigma + 6 * vol, nx, ny, nz);
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  double checksum = 0.0;
  for (int i = 0; i < vol; ++i) checksum += npsi[i];
  std::printf("Checksum: %.6f\n", checksum);
  std::printf("%s\n", std::isfinite(checksum) ? "PASS" : "FAIL");
  std::free(psi); std::free(sigma); std::free(npsi);
  return std::isfinite(checksum) ? 0 : 3;
}
