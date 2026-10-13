#define main benchmark_entry
#include "main.cpp"
#undef main
#include <algorithm>
#include <cstring>

// Independent direction-based, array-of-structures reference. Production uses
// CUDA's unrolled streaming/equilibrium and structure-of-arrays populations.
static const int vectors[19][3] = {
  {0,0,0}, {-1,0,0}, {0,-1,0}, {0,0,-1}, {-1,-1,0}, {-1,1,0},
  {-1,0,-1}, {-1,0,1}, {0,-1,-1}, {0,-1,1}, {1,0,0}, {0,1,0},
  {0,0,1}, {1,1,0}, {1,-1,0}, {1,0,1}, {1,0,-1}, {0,1,1}, {0,1,-1}
};
static double weight(int q) { return q == 0 ? 1./3. : (q <= 3 || (q>=10 && q<=12)) ? 1./18. : 1./36.; }
static int reverse_direction(int q)
{
  for (int other = 0; other < 19; ++other)
    if (vectors[q][0] == -vectors[other][0] &&
        vectors[q][1] == -vectors[other][1] &&
        vectors[q][2] == -vectors[other][2]) return other;
  std::abort();
}
static size_t cell(int x, int y, int z, int n) { return size_t(x) + size_t(n)*(y+n*z); }

static void oracle_step(std::vector<double>& populations, int n, double lid,
                        double omega, std::vector<float>& velocity)
{
  auto next = populations; // Outer walls do not collide or get overwritten.
  for (int z = 1; z < n-1; ++z)
    for (int y = 1; y < n-1; ++y)
      for (int x = 1; x < n-1; ++x) {
        const size_t id = cell(x,y,z,n);
        double incoming[19];
        double density = 0., momentum[3]{};
        for (int q = 0; q < 19; ++q) {
          const int sx = x-vectors[q][0], sy = y-vectors[q][1], sz = z-vectors[q][2];
          const bool outer = sx == 0 || sy == 0 || sz == 0 ||
                             sx == n-1 || sy == n-1 || sz == n-1;
          incoming[q] = outer ? populations[id*19+reverse_direction(q)]
                              : populations[cell(sx,sy,sz,n)*19+q];
          // The source's moving z-min wall applies its x correction to all
          // positive-z incoming directions, including side-wall intersections.
          if (z == 1 && vectors[q][2] == 1)
            incoming[q] += 6. * weight(q) * (float(lid)*vectors[q][0]);
          density += incoming[q];
          for (int axis = 0; axis < 3; ++axis)
            momentum[axis] += vectors[q][axis] * incoming[q];
        }
        float u[3];
        for (int axis = 0; axis < 3; ++axis) {
          u[axis] = float(momentum[axis]/density);
          velocity[id*3+axis] = u[axis];
        }
        // Canonical independent D3Q19 equilibrium; evaluated in double.
        const double square = double(u[0])*u[0] + double(u[1])*u[1] + double(u[2])*u[2];
        for (int q = 0; q < 19; ++q) {
          const double projection = vectors[q][0]*double(u[0]) +
                                    vectors[q][1]*double(u[1]) + vectors[q][2]*double(u[2]);
          const double equilibrium = density*weight(q)*(1.+3.*projection+4.5*projection*projection-1.5*square);
          next[id*19+q] = (1.-omega)*incoming[q] + omega*equilibrium;
        }
      }
  populations.swap(next);
}

static int regression()
{
  State state(102);
  state.initialize();
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 150; ++i) state.advance(.02, relaxation(102), i == 149, i);
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  const double actual = state.energy(), expected = 2.09868507623;
  const bool ok = std::isfinite(actual) && std::fabs(actual-expected) < 1.e-7;
  std::printf("Source regression N=102 iteration=149 energy=%.12f expected=%.12f error=%.12g elapsed=%.6f s: %s\n",
              actual, expected, std::fabs(actual-expected), seconds, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

int main(int argc, char** argv)
{
  if (argc == 2 && std::strcmp(argv[1], "--regression") == 0) return regression();
  if (argc != 1) return 1;
  bool ok = true;
  double population_error = 0., velocity_error = 0.;
  for (int n : {3, 6, 9}) {
    State state(n);
    state.initialize();
    const size_t cells = state.flags.size();
    // Analytically known equilibrium: no moving lid, uniform rho=1, u=0.
    for (int i = 0; i < 5; ++i) state.advance(0., 1.2, true, i);
    for (int q = 0; q < 19; ++q)
      for (size_t id = 0; id < cells; ++id)
        ok &= std::fabs(state.vars.f0[size_t(q)*cells+id]-weight(q)) < 1.e-14;
    ok &= state.energy() == 0.;
    state.initialize();
    std::vector<double> reference(cells*19);
    std::vector<float> velocity(cells*3, 0.f);
    // Deterministic non-equilibrium population perturbations exercise pull,
    // reflection, moving-wall correction and collision in every direction.
    for (int q = 0; q < 19; ++q)
      for (size_t id = 0; id < cells; ++id) {
        const double value = state.vars.f0[size_t(q)*cells+id] +
                             1.e-5 * (int((id*7+q*13)%17)-8);
        state.vars.f0[size_t(q)*cells+id] = value;
        state.vars.f1[size_t(q)*cells+id] = value;
        reference[id*19+q] = value;
      }
    for (int iteration = 0; iteration < 20; ++iteration) {
      state.advance(.02, relaxation(n), true, iteration);
      oracle_step(reference, n, .02, relaxation(n), velocity);
      for (int q = 0; q < 19; ++q)
        for (size_t id = 0; id < cells; ++id) {
          const double actual = state.vars.f0[size_t(q)*cells+id];
          population_error = std::max(population_error, std::fabs(actual-reference[id*19+q]));
          ok &= std::isfinite(actual) && std::isfinite(reference[id*19+q]);
        }
      for (int axis = 0; axis < 3; ++axis)
        for (size_t id = 0; id < cells; ++id)
          velocity_error = std::max(velocity_error,
            std::fabs(double(state.velocity[size_t(axis)*cells+id])-velocity[id*3+axis]));
    }
  }
  // The generic oracle deliberately evaluates equilibrium in double instead
  // of the source's mixed float/double expressions. Use a tight 1e-7 bound.
  ok &= population_error < 1.e-7 && velocity_error < 1.e-7;
  std::printf("Independent generic D3Q19 oracle: max population error %.12g; max velocity error %.12g\n",
              population_error, velocity_error);
  std::printf("Uniform-equilibrium analytical test and independent 20-step oracle: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
