#include <chrono>
#include <random>
#include <new>
#include <vector>
#include <cerrno>
#include <climits>
#include <cmath>
#include <stdexcept>
#include "util.h"
#include "kernels.cpp"

static void dump_state(const char *path,const float *a,const float *b,unsigned n) {
  FILE *f=fopen(path,"wb");
  if(!f) throw std::runtime_error("Cannot open state dump");
  bool ok=fwrite(a,sizeof(float),n,f)==n && fwrite(b,sizeof(float),n,f)==n;
  if(fclose(f) || !ok) throw std::runtime_error("State dump write failed");
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <timesteps>\n", argv[0]);
    return 1;
  }
  char *end=nullptr; errno=0;
  unsigned long steps=strtoul(argv[1],&end,10);
  if(errno || argv[1][0]=='-' || end==argv[1] || *end || steps>UINT_MAX) {
    fprintf(stderr,"Invalid timesteps\n"); return 1;
  }
  unsigned int timesteps=static_cast<unsigned>(steps);
  try {

  unsigned int mx = 128;
  unsigned int my = 128;
  unsigned int mz = 128;
  unsigned int ncells = mx * my * mz;
  unsigned int pencils = 2;
  bool zeroflux = true;

  // reaction settings of kinetic system
  float Da = 0.16;            // diffusion constant of A
  float Db = 0.08;            // diffusion constant of B
  float dt = 0.25;            // temporal discretization
  float dx = 0.5;             // spatial discretization

  // generalized kinetic parameters
  float c1 = 0.0392;
  float c2 = 0.0649;

  printf("Starting time-integration\n");
  // build initial concentrations
  printf("Constructing initial concentrations...\n");
  // concentration of components A and B
  std::vector<float> av(ncells),bv(ncells),dxv(ncells),dyv(ncells),dzv(ncells),
                     rav(ncells),rbv(ncells),dav(ncells),dbv(ncells);
  float *a=av.data(),*b=bv.data(),*dx2=dxv.data(),*dy2=dyv.data(),*dz2=dzv.data(),
        *ra=rav.data(),*rb=rbv.data(),*da=dav.data(),*db=dbv.data();

  build_input_central_cube(ncells, mx, my, mz, a, b, 1.0f, 0.0f, 0.5f, 0.25f, 0.05f);

  if(const char *path=getenv("REACTION_INPUT_DUMP")) dump_state(path,a,b,ncells);
  fflush(stdout);
{
  // set constants
  float diffcon_a = Da / (dx * dx);
  float diffcon_b = Db / (dx * dx);

  // keep track of time
  auto start = std::chrono::steady_clock::now();

  for(unsigned int t=0; t<timesteps; t++) {

    // calculate laplacian for A
    if(zeroflux) {
      // x2 derivative
      derivative_x2_zeroflux(a, dx2, mx, my, mz, pencils);

      // y2 derivative
      derivative_y2_zeroflux(a, dy2, mx, my, mz, pencils);

      // z2 derivative
      derivative_z2_zeroflux(a, dz2, mx, my, mz, pencils);
    } else {
      // x2 derivative
      derivative_x2_pbc(a, dx2, mx, my, mz, pencils);

      // y2 derivative
      derivative_y2_pbc(a, dy2, mx, my, mz, pencils);

      // z2 derivative
      derivative_z2_pbc(a, dz2, mx, my, mz, pencils);
    }

    // sum all three derivative components
    construct_laplacian(da, dx2, dy2, dz2, ncells, diffcon_a);

    // calculate laplacian for B
    if(zeroflux) {
      // x2 derivative
      derivative_x2_zeroflux(b, dx2, mx, my, mz, pencils);

      // y2 derivative
      derivative_y2_zeroflux(b, dy2, mx, my, mz, pencils);

      // z2 derivative
      derivative_z2_zeroflux(b, dz2, mx, my, mz, pencils);
    } else {
      // x2 derivative
      derivative_x2_pbc(b, dx2, mx, my, mz, pencils);

      // y2 derivative
      derivative_y2_pbc(b, dy2, mx, my, mz, pencils);

      // z2 derivative
      derivative_z2_pbc(b, dz2, mx, my, mz, pencils);
    }

    // sum all three derivative components
    construct_laplacian(db, dx2, dy2, dz2, ncells, diffcon_b);

    // calculate reaction
    reaction_gray_scott(a, b, ra, rb, ncells, c1, c2);

    // update
    update(a, b, da, db, ra, rb, ncells, dt);
  }

  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> elapsed_seconds = end-start;
  printf("timesteps: %d\n", timesteps);
  printf("Total kernel execution time:     %12.3f s\n\n", elapsed_seconds.count());
}
  for(unsigned i=0;i<ncells;++i) if(!std::isfinite(a[i]) || !std::isfinite(b[i]))
    throw std::runtime_error("Nonfinite reaction output");
  if(const char *path=getenv("REACTION_OUTPUT_DUMP")) dump_state(path,a,b,ncells);
  // output lowest and highest values
  stats(a, b, ncells);

  } catch(const std::exception &e) { fprintf(stderr,"Error: %s\n",e.what()); return 1; }
  return 0;
}
