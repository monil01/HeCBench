// Verification only: production never calls these independent oracles.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "binomialOptions.h"

extern "C" void binomialOptionsGPU(real *, TOptionData *, int, int);
extern "C" void binomialOptionsCPU(real &, TOptionData);
extern "C" void BlackScholesCall(real &, TOptionData);

static unsigned long long checks = 0;
static bool observe = false;
static std::vector<TOptionData> observed_options;
static std::vector<real> phase_state;
static real phase_up, phase_down;

static void require(bool ok, const char *what, int option = -1, int index = -1)
{
  ++checks;
  if (!ok) {
    std::fprintf(stderr, "FAIL %s option=%d index=%d\n", what, option, index);
    std::exit(1);
  }
}

static bool identical(real a, real b)
{
  return std::memcmp(&a, &b, sizeof(real)) == 0;
}

// Reconstruct source-rounded CRR coefficients without production helpers.
static void parameters(TOptionData o, real &v, real &up, real &down)
{
  real dt = o.T / (real)NUM_STEPS;
  v = o.V * std::sqrt(dt);
  real rd = o.R * dt;
  real growth = std::exp(rd), discount = std::exp(-rd);
  real u = std::exp(v), d = std::exp(-v);
  real p = (growth - d) / (u - d);
  up = p * discount;
  down = ((real)1 - p) * discount;
}

static real terminal(TOptionData o, real v, int index)
{
#ifdef DOUBLE_PRECISION
  real x = o.S * exp(v * (2.0 * index - NUM_STEPS)) - o.X;
#else
  real x = o.S * expf(v * (2.0f * index - NUM_STEPS)) - o.X;
#endif
  return x > 0 ? x : 0;
}

// Independent full-width two-snapshot triangular tree; no lanes, exchanges,
// blocked active rule, or in-place production updates.
static real snapshot_tree(TOptionData o)
{
  real v, up, down;
  parameters(o, v, up, down);
  std::vector<real> old(NUM_STEPS + 1), next(NUM_STEPS + 1);
  for (int k = 0; k <= NUM_STEPS; ++k) old[k] = terminal(o, v, k);
  for (int width = NUM_STEPS; width; --width) {
    for (int k = 0; k < width; ++k)
      next[k] = up * old[k + 1] + down * old[k];
    old.swap(next);
  }
  return old[0];
}

// Phase oracle has a flat snapshot, including source-computed extra cells
// outside the mathematical triangle and the frozen terminal sentinel. Check
// every private slot, all 129 exchanges, inactive lanes, and both halo phases.
void binomialPhaseAudit(int bid, int remaining, const real call[][17], const real *exchange)
{
  if (!observe) return;
  if (remaining == NUM_STEPS) {
    real v;
    parameters(observed_options[bid], v, phase_up, phase_down);
    phase_state.resize(NUM_STEPS + 1);
    for (int k = 0; k <= NUM_STEPS; ++k)
      phase_state[k] = terminal(observed_options[bid], v, k);
  }
  const std::vector<real> before = phase_state;
  for (int k = 0; k < NUM_STEPS; ++k) {
    if ((k / 16) * 16 <= remaining)
      phase_state[k] = phase_up * before[k + 1] + phase_down * before[k];
    require(identical(call[k / 16][k % 16], phase_state[k]),
            "all private phase values", bid, k);
  }
  for (int lane = 0; lane < 128; ++lane) {
    require(identical(exchange[lane], before[lane * 16]), "published snapshot", bid, lane);
    require(identical(call[lane][16], before[(lane + 1) * 16]),
            "private halo snapshot", bid, lane);
  }
  require(identical(exchange[128], before[NUM_STEPS]), "terminal sentinel", bid);
}

// Closed binomial expectation: log PMF/combination coefficients, no tree or
// production preprocessing. Long double is oracle-only, never a kernel change.
static long double expectation(TOptionData o)
{
  long double dt = (long double)o.T / NUM_STEPS;
  long double v = (long double)o.V * sqrtl(dt);
  long double u = expl(v), d = expl(-v);
  long double p = (expl((long double)o.R * dt) - d) / (u - d);
  long double total = 0;
  for (int k = 0; k <= NUM_STEPS; ++k) {
    long double payoff = (long double)o.S * expl(v * (2 * k - NUM_STEPS)) - o.X;
    if (payoff <= 0) continue;
    long double logp = lgammal(NUM_STEPS + 1.L) - lgammal(k + 1.L)
                     - lgammal(NUM_STEPS - k + 1.L)
                     + k * logl(p) + (NUM_STEPS - k) * log1pl(-p);
    total += expl(logp) * payoff;
  }
  return total * expl(-(long double)o.R * o.T);
}

static long double black_scholes(TOptionData o)
{
  long double s = o.S, x = o.X, t = o.T, r = o.R, v = o.V;
  if (s == 0) return 0;
  if (x == 0) return s;
  long double d1 = (logl(s / x) + (r + v*v/2)*t) / (v*sqrtl(t));
  long double d2 = d1 - v*sqrtl(t);
  return s * erfcl(-d1/sqrtl(2.L))/2 - x*expl(-r*t)*erfcl(-d2/sqrtl(2.L))/2;
}

static real random_between(real low, real high)
{
  real t = (real)std::rand() / (real)RAND_MAX;
  return ((real)1 - t) * low + t * high;
}

static void check_batch(std::vector<TOptionData> options, bool phases, int repetitions,
                        const char *label)
{
  const int count = (int)options.size();
  std::vector<real> output(count + 2, (real)-9876);
  observed_options = options;
  observe = phases;
  binomialOptionsGPU(output.data() + 1, options.data(), count, repetitions);
  observe = false;
  require(output.front() == (real)-9876 && output.back() == (real)-9876, "output bounds");
  real source_delta = 0, source_sum = 0;
  long double closed_delta = 0, closed_sum = 0, bs_delta = 0, bs_sum = 0;
  for (int n = 0; n < count; ++n) {
    real actual = output[n + 1], source;
    binomialOptionsCPU(source, options[n]); // unchanged original OMP CPU helper
    require(std::isfinite(actual), "finite output", n);
    require(identical(actual, snapshot_tree(options[n])), "independent snapshot tree", n);
    require(identical(actual, source), "actual original CPU output", n);
    source_delta += fabs(actual - source);
    source_sum += source;
    long double closed = expectation(options[n]), bs = black_scholes(options[n]);
    if (count == MAX_OPTIONS)
      std::printf("value %d actual=%a source=%a closed=%.12Lg BS=%.12Lg\n",
                  n, (double)actual, (double)source, closed, bs);
    closed_delta += fabsl(actual - closed);
    closed_sum += fabsl(closed);
    bs_delta += fabsl(actual - bs);
    bs_sum += fabsl(bs);
    // Known linear/zero-payoff limits with the SAME source native tolerance.
    if (options[n].S == 0) require(actual == 0, "zero underlying", n);
    if (options[n].X == 0)
      require(fabsl(actual - options[n].S) <= 5e-4L * options[n].S, "zero strike", n);
  }
  require(source_delta <= (real)5e-4 * source_sum, "unchanged native source L1");
  require(closed_delta <= 5e-4L * closed_sum, "closed binomial expectation L1");
  require(bs_delta <= 5e-4L * bs_sum, "independent erfc Black-Scholes L1");
  std::printf("%s: options=%d diagnostic_recomputations=%d source_L1=%.9g closed_L1=%.9Lg BS_L1=%.9Lg\n",
              label, count, repetitions, (double)(source_delta/source_sum),
              closed_delta/closed_sum, bs_delta/bs_sum);
}

int main()
{
  static_assert(NUM_STEPS == 2048 && MAX_OPTIONS == 1024 && NUM_ITERATIONS == 1000,
                "original standard contract changed");
  std::vector<TOptionData> original(MAX_OPTIONS);
  std::srand(123);
  for (int n = 0; n < MAX_OPTIONS; ++n) {
    original[n] = {random_between(5.f, 30.f), random_between(1.f, 100.f),
                   random_between(.25f, 10.f), .06f, .10f};
  }
  // This is explicitly a diagnostic single evaluation, NOT the standard run.
  check_batch(original, false, 1, "all original seed123 outputs");
  std::vector<TOptionData> fixtures = {
    {20,20,1,.06f,.10f}, {0,10,1,.06f,.10f}, {20,0,1,.06f,.10f},
    {30,1,.25f,.06f,.10f}, {5,100,.25f,.06f,.10f},
    {20,20,2,-.02f,.35f}, {17,25,10,.06f,.10f}};
  check_batch(fixtures, true, 3, "phase/limits/signed-rate/near-strike");
  // Arbitrary supported tail count verifies bid iteration and untouched guards.
  check_batch(std::vector<TOptionData>(original.begin(), original.begin()+129),
              false, 2, "129-option tail and physical recomputations");
  // Original API optN=0 is a no-write invocation (positive iteration count).
  real guard = 123;
  binomialOptionsGPU(&guard, original.data(), 0, 1);
  require(guard == 123, "empty option batch");
  // Unsupported financial limits are intentionally not repaired with a new
  // production formula: source p is 0/0 for zero maturity/volatility. Verify
  // that both source and translated kernel retain NaN, NOT finite accuracy.
  std::vector<TOptionData> limits = {{20, 10, 0, .06f, .10f},
                                    {20, 10, 1, .06f, 0}};
  real limit_output[2];
  binomialOptionsGPU(limit_output, limits.data(), 2, 1);
  for (int n = 0; n < 2; ++n) {
    real source;
    binomialOptionsCPU(source, limits[n]);
    require(std::isnan(limit_output[n]) && std::isnan(source), "source singular limit retained", n);
  }
  std::printf("LIMIT zero T/V: original source NaN retained; not finite-accuracy PASS\n");
  std::printf("PASS %llu checks; original source CPU + independent math; real=%zu bytes\n",
              checks, sizeof(real));
  return 0;
}
