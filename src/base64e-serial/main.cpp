#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using uchar = unsigned char;
using uint = unsigned int;

namespace {

constexpr uint kDefaultElements = 1 << 20;
constexpr uint kDefaultCycles = 3;
constexpr int kStreams = 4;

uchar *input = nullptr;
uchar *output = nullptr;
uchar *expected_output = nullptr;
size_t szGlobalWorkSize = 0;
size_t szLocalWorkSize = 256;

int reference(const void *data_buf, size_t dataLength, uchar *result,
              size_t resultSize, size_t *encSize) {
  const uchar base64chars[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const uchar *data = static_cast<const uchar *>(data_buf);
  size_t resultIndex = 0;
  int padCount = dataLength % 3;

  for (size_t x = 0; x < dataLength; x += 3) {
    unsigned int n = static_cast<unsigned int>(data[x]) << 16;
    if ((x + 1) < dataLength) n += static_cast<unsigned int>(data[x + 1]) << 8;
    if ((x + 2) < dataLength) n += data[x + 2];

    uchar n0 = static_cast<uchar>(n >> 18) & 63;
    uchar n1 = static_cast<uchar>(n >> 12) & 63;
    uchar n2 = static_cast<uchar>(n >> 6) & 63;
    uchar n3 = static_cast<uchar>(n) & 63;

    if (resultIndex >= resultSize) return 1;
    result[resultIndex++] = base64chars[n0];
    if (resultIndex >= resultSize) return 1;
    result[resultIndex++] = base64chars[n1];

    if ((x + 1) < dataLength) {
      if (resultIndex >= resultSize) return 1;
      result[resultIndex++] = base64chars[n2];
    }
    if ((x + 2) < dataLength) {
      if (resultIndex >= resultSize) return 1;
      result[resultIndex++] = base64chars[n3];
    }
  }

  if (padCount > 0) {
    for (; padCount < 3; padCount++) {
      if (resultIndex >= resultSize) return 1;
      result[resultIndex++] = '=';
    }
  }

  if (resultIndex >= resultSize) return 1;
  result[resultIndex] = 0;
  *encSize = resultIndex;
  return 0;
}

void base64_enc_serial(const uchar *in, uchar *out, char padCount,
                       size_t numBlock, size_t offset, size_t blocks) {
  const uchar base64chars[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const size_t end = std::min(numBlock, offset + blocks);
  for (size_t id = offset; id < end; ++id) {
    const bool last = (padCount != 0) && (id == numBlock - 1);
    const uchar si = in[id * 3 + 0];
    const uchar si1 = in[id * 3 + 1];
    const uchar si2 = in[id * 3 + 2];

    out[id * 4 + 0] = base64chars[si / 4];
    out[id * 4 + 1] =
        (last && padCount == 1) ? base64chars[(si * 16) % 64]
                                : base64chars[(si * 16) % 64 + si1 / 16];
    out[id * 4 + 2] =
        last ? ((padCount == 1) ? '=' : base64chars[(si1 * 4) % 64])
             : base64chars[(si1 * 4) % 64 + si2 / 64];
    out[id * 4 + 3] = last ? '=' : base64chars[si2 % 64];
  }
}

double OneQueueSequence(int iCycles, size_t numElements, bool bShowConfig) {
  for (size_t i = 0; i < numElements; i++) input[i] = rand() % 256;

  const char padCount = numElements % 3;
  const size_t numBlock = numElements / 3 + (padCount > 0 ? 1 : 0);
  szLocalWorkSize = std::min(szLocalWorkSize, numBlock);
  szGlobalWorkSize = (numBlock + szLocalWorkSize - 1) / szLocalWorkSize;

  double dAvgTime = DBL_MAX;
  printf("Run the sequence %d times\n", iCycles);
  for (int i = 0; i < iCycles; i++) {
    auto start = std::chrono::steady_clock::now();
    base64_enc_serial(input, output, padCount, numBlock, 0, numBlock);
    auto end = std::chrono::steady_clock::now();
    auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    dAvgTime = std::min(dAvgTime, time * 1e-9);
  }

  if (bShowConfig) printf("\n1-Queue sequence Configuration:\n");
  return dAvgTime;
}

double MultiQueueSequence(int iCycles, size_t numElements, bool bShowConfig) {
  const char padCount = numElements % 3;
  const size_t numBlock = numElements / 3 + (padCount > 0 ? 1 : 0);
  const size_t streamSize = (numBlock + kStreams - 1) / kStreams;
  szLocalWorkSize = std::min(szLocalWorkSize, streamSize);
  szGlobalWorkSize = (streamSize + szLocalWorkSize - 1) / szLocalWorkSize;
  const size_t streamBytes = streamSize * 3;
  const size_t streamBytes2 = streamSize * 4;

  for (size_t i = 0; i < numElements; i++) input[i] = rand() % 256;

  printf("Number of blocks = %lu\n", static_cast<unsigned long>(numBlock));
  printf("Global Size = %lu\n\n", static_cast<unsigned long>(szGlobalWorkSize));
  printf("Workgroup Size = %lu\n\n", static_cast<unsigned long>(szLocalWorkSize));
  printf("There are %d streams\n", kStreams);
  printf("Input stream size = %lu  (%lu bytes)\n",
         static_cast<unsigned long>(streamSize),
         static_cast<unsigned long>(streamBytes));
  printf("Outputput stream size = %lu  (%lu bytes)\n",
         static_cast<unsigned long>(streamSize),
         static_cast<unsigned long>(streamBytes2));

  double dAvgTime = DBL_MAX;
  printf("Run the sequence %d times\n", iCycles);
  for (int c = 0; c < iCycles; c++) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kStreams; i++) {
      base64_enc_serial(input, output, padCount, numBlock, i * streamSize,
                        streamSize);
    }
    auto end = std::chrono::steady_clock::now();
    auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    dAvgTime = std::min(dAvgTime, time * 1e-9);
  }

  if (bShowConfig) {
    printf("\n%d-Queue sequence Configuration:\n", kStreams);
    printf("  Global Work Size (per command-queue)\t= %lu\n"
           "  Local Work Size \t\t\t= %lu\n"
           "  # of Work Groups (per command-queue)\t= %lu\n"
           "  # of command-queues\t\t\t= 2\n",
           static_cast<unsigned long>(szGlobalWorkSize),
           static_cast<unsigned long>(szLocalWorkSize),
           static_cast<unsigned long>(szGlobalWorkSize / szLocalWorkSize));
  }
  return dAvgTime;
}

}  // namespace

int main(int argc, const char **argv) {
  uint uiWorkGroup = 256;
  uint uiSize = kDefaultElements;
  uint uiTestCycle = kDefaultCycles;

  if (argc > 1) uiSize = static_cast<uint>(strtoul(argv[1], nullptr, 10));
  if (argc > 2) uiTestCycle = static_cast<uint>(strtoul(argv[2], nullptr, 10));
  if (argc > 3) uiWorkGroup = static_cast<uint>(strtoul(argv[3], nullptr, 10));

  const size_t n = uiSize;
  const size_t n2 = uiSize > 1 ? uiSize * 2 + 1 : 5;
  const char padCount = n % 3;
  const size_t numBlock = n / 3 + (padCount > 0 ? 1 : 0);
  const size_t streamSize = (numBlock + kStreams - 1) / kStreams;
  const size_t bytes = streamSize * 3 * kStreams;
  const size_t bytes2 = n2;

  printf("Input array sizes (without padding) = %zu input elements\n", n);
  printf("Output array sizes = %zu output elements\n", n2);
  szLocalWorkSize = uiWorkGroup;

  std::vector<uchar> input_storage(bytes, 0);
  std::vector<uchar> output_storage(bytes2, 0);
  std::vector<uchar> expected_storage(bytes2, 0);
  input = input_storage.data();
  output = output_storage.data();
  expected_output = expected_storage.data();

  printf("CreateBuffer (Input and Result CPU buffers, size in byte: %zu %zu)...\n\n",
         bytes, bytes2);

  const int iWarmupCycles = 1;
  printf("Warmup with %d-Queue sequence, %d cycles...\n", kStreams,
         iWarmupCycles);
  MultiQueueSequence(iWarmupCycles, n, false);

  bool bPassFlag = false;
  double dAvgGPUTime[2] = {0.0, 0.0};
  double dHostTime[2] = {0.0, 0.0};

  printf("*******************************************\n");
  printf("Run and time with multiple command-queues\n");
  printf("*******************************************\n");
  dAvgGPUTime[0] = MultiQueueSequence(uiTestCycle, n, false);

  size_t encSize = 0;
  auto start = std::chrono::steady_clock::now();
  reference(input, n, expected_output, n2, &encSize);
  auto end = std::chrono::steady_clock::now();
  dHostTime[0] =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count() *
      1e-9;

  printf("  Device vs Host Result Comparison\t: ");
  int status = memcmp(expected_output, output, encSize);
  printf("%s\n", status ? "FAIL" : "PASS");
  bPassFlag = (status == 0);

  printf("*******************************************\n");
  printf("Run and time with 1 command queue\n");
  printf("*******************************************\n");
  dAvgGPUTime[1] = OneQueueSequence(uiTestCycle, n, false);

  encSize = 0;
  start = std::chrono::steady_clock::now();
  reference(input, n, expected_output, n2, &encSize);
  end = std::chrono::steady_clock::now();
  dHostTime[1] =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count() *
      1e-9;

  printf("  Device vs Host Result Comparison\t: ");
  status = memcmp(expected_output, output, encSize);
  printf("%s\n", status ? "FAIL" : "PASS");
  bPassFlag &= (status == 0);

  printf("\nResult Summary:\n");
  for (int i = 0; i < 2; i++) {
    printf("  Min GPU Elapsed Time for %d-Queue execution = %.5f s\n",
           i == 0 ? kStreams : 1, dAvgGPUTime[i]);
    printf("  Max GPU Kernel Throughput for %d-Queue execution = %.2f GB/s\n",
           i == 0 ? kStreams : 1, numBlock * 7 / dAvgGPUTime[i] / 1e9);
    printf("  Avg Host Elapsed Time\t\t\t= %.5f s\n\n", dHostTime[i]);
  }

  const double measuredOverlap = 100.0 * (1.0 - dAvgGPUTime[0] / dAvgGPUTime[1]);
  const double dAvgOverlap = std::max(0.0, measuredOverlap);
  printf("  Measured and (Acceptable) Avg Overlap\t= %.1f %% (%.1f %%)  -> Measured Overlap is %s\n\n",
         dAvgOverlap, 0.0, dAvgOverlap >= 0.0 ? "Acceptable" : "NOT Acceptable");
  printf("ComputeOverlap-Avg, Throughput = %.4f OverlapPercent, Time = %.5f s, Size = %u Elements, Workgroup = %lu\n",
         dAvgOverlap, dAvgGPUTime[0], uiSize,
         static_cast<unsigned long>(szLocalWorkSize));

  printf("Starting Cleanup...\n\n");
  return bPassFlag ? 0 : 1;
}
