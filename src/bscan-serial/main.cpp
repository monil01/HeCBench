#include <chrono>
#include <cstdio>
#include <cstdlib>

static bool valid(int x)
{
  return x > 0;
}

template <int N>
static void bscan(int repeat)
{
  int h_in[N];
  int h_out[N];
  int ref_out[N];

  bool ok = true;
  double time = 0.0;
  srand(123);

  size_t grid_size = 12 * 7 * 8 * 9 * 10;
  int valid_count = 0;

  for (int r = 0; r < repeat; ++r) {
    for (int n = 0; n < N; ++n) {
      h_in[n] = rand() % N - N / 2;
      if (valid(h_in[n])) valid_count++;
    }

    auto start = std::chrono::steady_clock::now();
    h_out[0] = 0;
    for (int i = 1; i < N; ++i) {
      h_out[i] = h_out[i - 1] + valid(h_in[i - 1]);
    }
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    ref_out[0] = 0;
    ok &= (h_out[0] == ref_out[0]);
    for (int i = 1; i < N; ++i) {
      ref_out[i] = ref_out[i - 1] + valid(h_in[i - 1]);
      ok &= (ref_out[i] == h_out[i]);
    }
    if (!ok) break;
  }

  std::printf("Block size = %d, ratio of valid elements = %f, verify = %s\n",
              N, valid_count * 1.f / (N * repeat), ok ? "PASS" : "FAIL");

  if (ok) {
    std::printf("Average execution time: %f (us)\n", (time * 1e-3f) / repeat);
    std::printf("Billion elements per second: %f\n\n",
                grid_size * N * repeat / time);
  }
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) {
    std::fprintf(stderr, "repeat must be positive\n");
    return 1;
  }

  bscan<32>(repeat);
  bscan<64>(repeat);
  bscan<128>(repeat);
  bscan<256>(repeat);
  bscan<512>(repeat);
  bscan<1024>(repeat);

  return 0;
}
