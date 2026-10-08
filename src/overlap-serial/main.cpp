#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define STREAM_COUNT 4

static int N = 1 << 20;
static int nreps = 10;
static int inner_reps = 5;
static int memsize = 0;

static std::vector<int> h_data_in[STREAM_COUNT];
static std::vector<int> h_data_out[STREAM_COUNT];

static void inc_kernel(std::vector<int>& out, const std::vector<int>& in)
{
  for (int idx = 0; idx < N; ++idx) {
    int value = in[idx];
    for (int i = 0; i < inner_reps; ++i) {
      value += 1;
    }
    out[idx] = value;
  }
}

static float process_with_streams(int streams_used)
{
  int current_stream = 0;
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < nreps; ++i) {
    int next_stream = (current_stream + 1) % streams_used;
    inc_kernel(h_data_out[current_stream], h_data_in[current_stream]);
    current_stream = next_stream;
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return time * 1e-6f;
}

static bool check()
{
  bool passed = true;
  for (int j = 0; j < STREAM_COUNT; ++j) {
    for (int i = 0; i < N; ++i) {
      passed &= (h_data_out[j][i] == inner_reps);
    }
  }
  return passed;
}

int main()
{
  std::printf("Length of the array = %d\n", N);
  memsize = N * static_cast<int>(sizeof(int));

  for (int i = 0; i < STREAM_COUNT; ++i) {
    h_data_in[i].assign(N, 0);
    h_data_out[i].assign(N, 0);
  }

  float serial_time = process_with_streams(1);
  float overlap_time = process_with_streams(STREAM_COUNT);

  std::printf("\nAverage measured timings over %d repetitions:\n", nreps);
  std::printf(" Avg. time when execution fully serialized\t: %f ms\n", serial_time / nreps);
  std::printf(" Avg. time when overlapped using %d streams\t: %f ms\n", STREAM_COUNT, overlap_time / nreps);
  std::printf(" Avg. speedup gained (serialized - overlapped)\t: %f\n", (serial_time - overlap_time) / nreps);

  std::printf("\nMeasured throughput:\n");
  std::printf(" Fully serialized execution\t\t: %f GB/s\n",
              (nreps * (memsize * 2e-6f)) / serial_time);
  std::printf(" Overlapped using %d streams\t\t: %f GB/s\n", STREAM_COUNT,
              (nreps * (memsize * 2e-6f)) / overlap_time);

  bool results = check();
  std::printf("\n%s\n", results ? "PASS" : "FAIL");
  return results ? EXIT_SUCCESS : EXIT_FAILURE;
}
