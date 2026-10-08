#include <cstdio>
#include <ctime>
#include <vector>

#ifndef NUM_BLOCKS
#define NUM_BLOCKS 32
#endif
#define NUM_THREADS 256

int main() {
  std::printf("CUDA Clock sample\n");
  std::vector<float> input(NUM_THREADS * 2);
  std::vector<float> output(NUM_BLOCKS);
  std::vector<std::clock_t> timer(NUM_BLOCKS * 2);
  for (int i = 0; i < NUM_THREADS * 2; ++i) input[i] = static_cast<float>(i);
  for (int b = 0; b < NUM_BLOCKS; ++b) {
    timer[b] = std::clock();
    float best = input[0];
    for (int i = 1; i < NUM_THREADS * 2; ++i) if (input[i] < best) best = input[i];
    output[b] = best;
    timer[NUM_BLOCKS + b] = std::clock();
  }
  long double totalBlockTime = 0;
  for (int i = 0; i < NUM_BLOCKS; ++i) totalBlockTime += timer[NUM_BLOCKS+i] - timer[i];
  std::clock_t minStart = timer[0], maxEnd = timer[NUM_BLOCKS];
  for (int i = 1; i < NUM_BLOCKS; ++i) {
    if (timer[i] < minStart) minStart = timer[i];
    if (timer[NUM_BLOCKS+i] > maxEnd) maxEnd = timer[NUM_BLOCKS+i];
  }
  auto total = maxEnd - minStart;
  if (total <= 0) total = 1;
  std::printf("Total clocks = %ld\n", static_cast<long>(total));
  std::printf("Execution efficiency = %Lf\n", 100 * totalBlockTime / static_cast<long double>(total));
  return 0;
}
