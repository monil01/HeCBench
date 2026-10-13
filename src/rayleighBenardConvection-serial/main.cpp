#include "convection.h"
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <exception>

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
    std::printf("Begin computation: \n"); std::fflush(stdout);
    const auto start = std::chrono::steady_clock::now();
    for (int c = 0; c < steps; ++c) {
      simulation.step();
      if (simulation.frames > simulation.dx2/4.f) {
        std::printf("Nusselt number: %.1f\n",simulation.nusselt());
        simulation.frames = 0;
      }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    std::printf("Total compute time: %f (s)\nAverage compute time per step: %f (s)\n",seconds,seconds/steps);
  } catch (const std::exception& error) {
    std::fprintf(stderr,"ERROR: %s\n",error.what()); return 1;
  }
  std::printf("Done.\n"); return 0;
}
