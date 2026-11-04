#include "convection.h"
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>

// Finite-validity reporting only; no stability or fluid-physics policy.
static bool finite_state(const Convection& s) {
  const std::vector<float>* fields[] = {
    &s.temperature, &s.sine_z, &s.sine_x, &s.eigen_inverse,
    &s.ztop, &s.zbottom, &s.quadrature, &s.volume_weights,
    &s.nu_top, &s.nu_bottom, &s.psi, &s.velocity_x, &s.velocity_z,
    &s.dx_temperature, &s.omega, &s.transform_buffer, &s.y, &s.buffer,
    &s.first, &s.second, &s.third, &s.intermediate
  };
  for (const auto* field : fields)
    for (float value : *field)
      if (!std::isfinite(value)) return false;
  const float scalars[] = {
    s.dx, s.dx2, s.omega_coefficient, s.dt, s.next_dt, s.frames,
    s.bottom_nusselt
  };
  for (float value : scalars)
    if (!std::isfinite(value)) return false;
  return true;
}

int main(int argc,char** argv) {
  if (argc != 2) { std::printf("Usage: %s <timesteps>\n",argv[0]); return 1; }
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(argv[1],&end,10);
  if (errno || end == argv[1] || *end || parsed < 1 || parsed > INT_MAX) {
    std::fprintf(stderr,"ERROR: timesteps must be a positive 32-bit integer\n"); return 1;
  }
  const int steps = static_cast<int>(parsed);
  const float dx = 1.f/(500-1.f);
  std::printf("M = %d. N = %d. DX = %E. Ra = %E.\n",500,1000,dx,100000000.f);
  std::printf("\nInitialization\nConfiguring host memory.\n");
  try {
    Convection simulation(500,1000);
    std::vector<float> emitted_nusselt;
    std::printf("Begin computation: \n"); std::fflush(stdout);
    const auto start = std::chrono::steady_clock::now();
    for (int c = 0; c < steps; ++c) {
      simulation.step();
      if (simulation.frames > simulation.dx2/4.f) {
        const float value = simulation.nusselt();
        emitted_nusselt.push_back(value);
        std::printf("Nusselt number: %.1f\n",value);
        simulation.frames = 0;
      }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::printf("Total compute time: %f (s)\nAverage compute time per step: %f (s)\n",seconds,seconds/steps);
    if (!finite_state(simulation))
      throw std::runtime_error("nonfinite final numerical state");
    for (float value : emitted_nusselt)
      if (!std::isfinite(value))
        throw std::runtime_error("nonfinite Nusselt output");
  } catch (const std::exception& error) {
    std::fprintf(stderr,"ERROR: %s\n",error.what()); return 1;
  }
  std::printf("Done.\n"); return 0;
}
