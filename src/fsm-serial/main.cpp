/*
   CPU serial reference for the HeCBench fsm benchmark.

   Derived from src/fsm-cuda/main.cu and kernels.h.  The serial port keeps the
   same trace generation, FSM scoring, final FSM verification, and PASS/FAIL
   contract, including the original population dimensions and stagnation cutoff.
   Independent populations and cooperative generations execute sequentially.
 */

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int REPEAT = 10;
constexpr unsigned int SEED = 1234;
constexpr int FSMSIZE = 8;
constexpr int TABSIZE = 32768;
constexpr int SERIAL_POPCNT = 1024;
constexpr int SERIAL_POPSIZE = 256;
constexpr int SERIAL_CUTOFF = 1;
constexpr int FSM_WORDS = FSMSIZE * 2;

struct Individual {
  std::array<unsigned char, FSM_WORDS> fsm{};
  unsigned int rndstate = 0;
  int hits = 0;
};

unsigned int lcg_random(unsigned int *seed)
{
  constexpr unsigned int a = 26757677u;
  constexpr unsigned int c = 1u;
  *seed = a * (*seed) + c;
  *seed &= 0x7fffffffu;
  return *seed;
}

void lcg_random_init(unsigned int *seed)
{
  constexpr unsigned int a = 26757677u;
  constexpr unsigned int c = 1u;
  *seed = a * (*seed) + c;
  *seed &= 0x7fffffffu;
}

int evaluate_fsm(const std::vector<unsigned short> &data,
                 const std::array<unsigned char, FSM_WORDS> &fsm)
{
  std::vector<unsigned char> state(TABSIZE, 0);
  int misses = 0;

  for (unsigned short value : data) {
    const int d = static_cast<int>(value);
    const int pc = (d >> 1) & (TABSIZE - 1);
    const int bit = d & 1;
    const int s = static_cast<int>(state[pc]);
    misses += bit ^ (s & 1);
    state[pc] = fsm[s + s + bit];
  }

  return static_cast<int>(data.size()) - misses;
}

std::array<unsigned char, FSM_WORDS> make_saturating_counter_fsm()
{
  std::array<unsigned char, FSM_WORDS> fsm{};

  for (int i = 0; i < FSMSIZE; i++) {
    fsm[i * 2 + 0] = static_cast<unsigned char>(std::max(0, i - 1));
    fsm[i * 2 + 1] = static_cast<unsigned char>(std::min(FSMSIZE - 1, i + 1));
  }

  return fsm;
}

int evaluate_saturating_counter(const std::vector<unsigned short> &data)
{
  const auto fsm = make_saturating_counter_fsm();
  std::vector<unsigned char> state(TABSIZE, 0);
  int misses = 0;

  for (unsigned short value : data) {
    const int d = static_cast<int>(value);
    const int pc = (d >> 1) & (TABSIZE - 1);
    const int bit = d & 1;
    const int s = static_cast<int>(state[pc]);
    misses += bit ^ (((s + s) / FSMSIZE) & 1);
    state[pc] = fsm[s + s + bit];
  }

  return static_cast<int>(data.size()) - misses;
}

int verify_fsm(const std::vector<unsigned short> &data,
               const std::array<unsigned char, FSM_WORDS> &fsm,
               int trans[FSMSIZE][2])
{
  std::vector<unsigned char> state(TABSIZE, 0);
  int misses = 0;

  for (int i = 0; i < FSMSIZE; i++) {
    for (int j = 0; j < 2; j++) {
      trans[i][j] = 0;
    }
  }

  for (unsigned short value : data) {
    const int d = static_cast<int>(value);
    const int pc = (d >> 1) & (TABSIZE - 1);
    const int bit = d & 1;
    const int s = static_cast<int>(state[pc]);
    trans[s][bit]++;
    misses += bit ^ (s & 1);
    state[pc] = fsm[s + s + bit];
  }

  return static_cast<int>(data.size()) - misses;
}

std::array<unsigned char, FSM_WORDS> run_serial_ga(
    const std::vector<unsigned short> &data, int *besthits, int *generations)
{
  std::array<unsigned char, FSM_WORDS> global_best{};
  *besthits = 0;
  *generations = 0;

  for (int block = 0; block < SERIAL_POPCNT; block++) {
    std::vector<Individual> population(SERIAL_POPSIZE);

    for (int tid = 0; tid < SERIAL_POPSIZE; tid++) {
      const int id = tid + block * SERIAL_POPSIZE;
      population[tid].rndstate = SEED ^ static_cast<unsigned int>(id);
      lcg_random_init(&population[tid].rndstate);
      for (int i = 0; i < FSM_WORDS; i++) {
        population[tid].fsm[i] =
            static_cast<unsigned char>(lcg_random(&population[tid].rndstate) &
                                       (FSMSIZE - 1));
      }
    }

    int oldmax = 0;
    int same = 0;
    int sbest = 0;
    int smax = 0;

    do {
      smax = 0;
      sbest = 0;
      for (int tid = 0; tid < SERIAL_POPSIZE; tid++) {
        population[tid].hits = evaluate_fsm(data, population[tid].fsm);
        if (population[tid].hits >= smax) {
          smax = population[tid].hits;
          sbest = tid;
        }
      }

      (*generations)++;

      same++;
      if (oldmax < smax) {
        oldmax = smax;
        same = 0;
      }

      const auto best_fsm = population[sbest].fsm;
      for (int tid = 0; tid < SERIAL_POPSIZE; tid++) {
        int mutate = 0;
        if (tid != sbest && ((lcg_random(&population[tid].rndstate) & 7u) == 0u)) {
          mutate = 1;
        }

        for (int i = 0; i < FSM_WORDS; i++) {
          const int rnd = static_cast<int>(lcg_random(&population[tid].rndstate) &
                                           lcg_random(&population[tid].rndstate));
          if (tid == sbest) {
            continue;
          }
          if (mutate) {
            population[tid].fsm[i] =
                static_cast<unsigned char>((best_fsm[i] ^ rnd) & (FSMSIZE - 1));
          } else {
            population[tid].fsm[i] = static_cast<unsigned char>(
                (population[tid].fsm[i] & rnd) | (best_fsm[i] & ~rnd));
          }
        }
      }
    } while (same < SERIAL_CUTOFF);

    if (smax > *besthits || (smax == *besthits && block >= 0)) {
      *besthits = smax;
      global_best = population[sbest].fsm;
    }
  }

  return global_best;
}

}  // namespace

int main(int argc, char *argv[])
{
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s trace_length\n", argv[0]);
    return -1;
  }

  const int length = std::atoi(argv[1]);

  assert(sizeof(unsigned short) == 2);
  assert(0 < length);
  assert((FSMSIZE & (FSMSIZE - 1)) == 0);
  assert((TABSIZE & (TABSIZE - 1)) == 0);
  assert((0 < FSMSIZE) && (FSMSIZE <= 256));
  assert((0 < TABSIZE) && (TABSIZE <= 32768));
  assert(0 < SERIAL_POPCNT);
  assert((0 < SERIAL_POPSIZE) && (SERIAL_POPSIZE <= 1024));
  assert(0 < SERIAL_CUTOFF);

  std::vector<unsigned short> data(length);
  std::srand(123);
  for (int i = 0; i < length; i++) {
    data[i] = static_cast<unsigned short>(std::rand());
  }

  std::printf("%d\t#kernel execution times\n", REPEAT);
  std::printf("%d\t#fsm size\n", FSMSIZE);
  std::printf("%d\t#entries\n", length);
  std::printf("%d\t#tab size\n", TABSIZE);
  std::printf("%d\t#blocks\n", SERIAL_POPCNT);
  std::printf("%d\t#threads\n", SERIAL_POPSIZE);
  std::printf("%d\t#cutoff\n", SERIAL_CUTOFF);

  int besthits = 0;
  int generations = 0;
  std::array<unsigned char, FSM_WORDS> best{};

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < REPEAT; i++) {
    best = run_serial_ga(data, &besthits, &generations);
  }
  const auto end = std::chrono::steady_clock::now();
  const auto ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  const double avg_runtime = static_cast<double>(ns) * 1.0e-9 / REPEAT;
  std::printf("%.6lf\t#runtime [s]\n", avg_runtime);

  const double throughput =
      avg_runtime > 0.0
          ? 1.0e-9 * SERIAL_POPSIZE * generations * length / avg_runtime
          : 0.0;
  std::printf("%.6lf\t#throughput [Gtr/s]\n", throughput);

  const int sudhits = evaluate_saturating_counter(data);
  std::printf("%d\t#sudcnt hits\n", sudhits);
  std::printf("%d\t#GAfsm hits\n", besthits);

  std::printf("%.3lf%%\t#sudcnt hits\n", 100.0 * sudhits / length);
  std::printf("%.3lf%%\t#GAfsm hits\n\n", 100.0 * besthits / length);

  int trans[FSMSIZE][2];
  const int verified_hits = verify_fsm(data, best, trans);
  const bool ok = (verified_hits == besthits);
  std::printf("%s\n", ok ? "PASS" : "FAIL");

#ifdef DEBUG
  for (int bit = 0; bit < 2; bit++) {
    for (int s = 0; s < FSMSIZE; s++) {
      const int d = best[s + s + bit];
      std::printf("%c%d %c%d %d\n", (s & 1) ? 'P' : 'N', s / 2,
                  (d & 1) ? 'P' : 'N', d / 2,
                  ((bit * 2) - 1) * trans[s][bit]);
    }
  }
#else
  (void)trans;
#endif

  return ok ? 0 : 1;
}
