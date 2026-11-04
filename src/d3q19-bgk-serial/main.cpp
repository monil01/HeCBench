#include <cerrno>
#include <climits>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>
#include "kernels.h"

struct State {
  BoxCU domain;
  std::vector<double> f0, f1, rho;
  std::vector<float> velocity;
  std::vector<flag_type> flags, directions;
  std::vector<int> masks;
  lbm_vars vars{};

  explicit State(int n) {
    domain.nx = domain.ny = domain.nz = n;
    const size_t cells = size_t(n) * n * n;
    f0.resize(19 * cells);
    f1.resize(19 * cells);
    rho.resize(cells);
    velocity.resize(3 * cells);
    flags.resize(cells, fluid);
    directions.resize(cells, 0);
    // CUDA source uses |= on cudaMalloc memory without initialization.
    // Zero is the mathematically required initial boundary bitmask.
    masks.resize(cells, 0);
    vars.f0 = f0.data(); vars.f1 = f1.data(); vars.r = rho.data();
    vars.u_star = {velocity.data(), velocity.data()+cells, velocity.data()+2*cells};
    vars.boundary_flag = flags.data(); vars.boundary_dirs = directions.data();
    vars.boundary_values = masks.data();
    outer_wall walls{bounce, bounce, bounce, bounce, moving_wall, bounce};
    make_flag(flags.data(), masks.data(), directions.data(), domain, walls, n, n, n, 0);
    find_wall(flags.data(), directions.data(), masks.data(), domain, 0);
  }

  void initialize() {
    vars.f0 = f0.data(); vars.f1 = f1.data();
    init_velocity_g(vars, domain, domain, domain.nz, 0.f, 0.f, 0.f, 1.);
  }
  void advance(double lid, double omega, bool output, int iteration) {
    collide_and_stream_g(vars, domain, lid, omega, output, iteration);
    double* old = vars.f0;
    vars.f0 = vars.f1;
    vars.f1 = old;
  }
  double energy() const {
    double result = 0.;
    const size_t cells = flags.size();
    // Keep float products/addition before the double accumulation, as CUDA's
    // host output loop does; this matters for the 1e-7 regression tolerance.
    for (size_t i = 0; i < cells; ++i)
      result += velocity[i]*velocity[i] + velocity[cells+i]*velocity[cells+i] +
                velocity[2*cells+i]*velocity[2*cells+i];
    return result * .5;
  }

  // Validation only: inspect final numerical outputs without changing them.
  bool finite_outputs() const {
    bool finite = true;
    for (double value : f0) finite = std::isfinite(value) && finite;
    for (double value : f1) finite = std::isfinite(value) && finite;
    for (double value : rho) finite = std::isfinite(value) && finite;
    for (float value : velocity) finite = std::isfinite(value) && finite;
    return std::isfinite(energy()) && finite;
  }
};

static double relaxation(int n) { return 1. / (3. * (.02 * (n-2.) / 100.) + .5); }

static double run_benchmark(State& state, bool& valid)
{
  const int n = state.domain.ny;
  const int warmup = 1000, iterations = 2000, output_frame = 2000;
  const double ulb = .02, dx = 1. / (n-2.), dt = dx * ulb;
  const double omega = relaxation(n);
  std::printf("omega = %f\n", omega);
  state.initialize();
  auto start = std::chrono::steady_clock::now();
  int measured = 0;
  std::printf("Starting %d warmup iterations\n", warmup);
  for (int iter = 0; iter < iterations; ++iter) {
    const bool output = iter < warmup && iter > 0 &&
                       (iter % output_frame == 0 || iter == 149);
    if (iter == warmup) {
      std::printf("Starting %d benchmark iterations\n", iterations-warmup);
      start = std::chrono::steady_clock::now();
    }
    if (iter >= warmup) ++measured;
    state.advance(ulb, omega, output, iter);
    if (output) {
      const double energy = state.energy();
      std::printf("energy %f iteration %d \n", energy*dx*dx/(dt*dt), iter);
      if (iter == 149 && n == 102) {
        std::printf("Regression test at iteration %d: Average energy LU = %f", iter, energy);
        if (std::isfinite(energy) && std::fabs(energy-2.09868507623) < 1.e-7)
          std::printf(": OK\n");
        else {
          std::printf(": FAILED\nExpected the value %f\n", 2.09868507623);
          valid = false;
        }
      }
    }
  }
  const auto end = std::chrono::steady_clock::now();
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  // Keep validation outside the timed region and preserve every physical step.
  if (!state.finite_outputs()) {
    std::printf("Validation: FAILED (nonfinite final state or energy)\n");
    valid = false;
  }
  return (double(state.flags.size()) * measured / (ns*1.e-9f)) / 1.e6;
}

int main(int argc, char** argv)
{
  if (argc != 2) {
    std::printf("Usage: %s <N>\nN: domain size in each dimension\n", argv[0]);
    return 1;
  }
  char* end;
  errno = 0;
  const long size = std::strtol(argv[1], &end, 10);
  if (errno || end == argv[1] || *end || size < 3 || size > 100000 ||
      size_t(size)*size*size > size_t(INT_MAX)/19) {
    std::fprintf(stderr, "Invalid domain size: require N >= 3 and 19*N^3 <= INT_MAX\n");
    return 1;
  }
  try {
    State state{int(size)};
    bool valid = true;
    double mlups[10];
    for (int i = 0; i < 10; ++i) mlups[i] = run_benchmark(state, valid);
    std::printf("\nPerformance: MLUPS\n");
    for (double value : mlups) std::printf("%.4f\n", value);
    return valid ? 0 : 1;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "Allocation/runtime error: %s\n", error.what());
    return 1;
  }
}
