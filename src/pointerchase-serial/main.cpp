#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr uint64_t kDefaultAccessCount = 1000000;
constexpr uint64_t kDefaultBufferSize = 2ULL * 1024ULL * 1024ULL;
constexpr uint32_t kStrideLen = 16;
constexpr uint32_t kSerialBlockCount = 1;
volatile uintptr_t g_pointer_sink = 0;

struct LatencyNode {
  LatencyNode *next;
};

uint64_t parse_positive_u64(const char *text, const char *name) {
  char *end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (end == text || *end != '\0' || value == 0) {
    std::fprintf(stderr, "Invalid %s: %s\n", name, text);
    std::exit(EXIT_FAILURE);
  }
  return static_cast<uint64_t>(value);
}

void initBuffer(std::vector<LatencyNode> &buffer) {
  const uint64_t n_ptrs = buffer.size();
  for (uint64_t i = 0; i < n_ptrs; ++i) {
    buffer[i].next = &buffer[(i + kStrideLen) % n_ptrs];
  }
}

void ptrChasingKernel(LatencyNode *data, uint64_t accesses) {
  LatencyNode *p = data;
  for (uint64_t i = 0; i < accesses; ++i) {
    p = p->next;
  }

  // Keep the terminal pointer observable, matching the CUDA optimization guard.
  if (p == nullptr) {
    assert(false);
  }
  g_pointer_sink ^= reinterpret_cast<uintptr_t>(p);
}

double latencyPtrChaseKernel(LatencyNode *data, uint64_t memAccessCnt,
                             uint32_t blockCount) {
  double latencySum = 0.0;
  for (uint32_t targetBlock = 0; targetBlock < blockCount; ++targetBlock) {
    (void)targetBlock;
    const auto start = std::chrono::steady_clock::now();
    ptrChasingKernel(data, memAccessCnt);
    const auto end = std::chrono::steady_clock::now();
    const auto latency =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    latencySum += static_cast<double>(latency);
  }
  return latencySum / static_cast<double>(memAccessCnt * blockCount);
}

} // namespace

int main(int argc, char **argv) {
  uint64_t buffer_size = kDefaultBufferSize;
  uint64_t access_count = kDefaultAccessCount;

  if (argc != 1 && argc != 3) {
    std::fprintf(stderr, "Usage: %s [buffer_bytes access_count]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (argc == 3) {
    buffer_size = parse_positive_u64(argv[1], "buffer_bytes");
    access_count = parse_positive_u64(argv[2], "access_count");
  }

  const uint64_t node_count = buffer_size / sizeof(LatencyNode);
  if (node_count == 0) {
    std::fprintf(stderr, "buffer_bytes must hold at least one pointer node\n");
    return EXIT_FAILURE;
  }

  std::vector<LatencyNode> buffer(node_count);
  initBuffer(buffer);

  const double lat =
      latencyPtrChaseKernel(buffer.data(), access_count, kSerialBlockCount);

  std::printf("Latency per access on device: %lf (ns)\n", lat);
  return EXIT_SUCCESS;
}
