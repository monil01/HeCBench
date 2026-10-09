#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define VOTE_DATA_GROUP 4

static void genVoteTestPattern(unsigned int* pattern, int size) {
  for (int i = 0; i < size / 4; i++) {
    pattern[i] = 0x00000000U;
  }
  for (int i = 2 * size / 8; i < 4 * size / 8; i++) {
    pattern[i] = (i & 0x01) ? static_cast<unsigned int>(i) : 0U;
  }
  for (int i = 2 * size / 4; i < 3 * size / 4; i++) {
    pattern[i] = (i & 0x01) ? 0U : static_cast<unsigned int>(i);
  }
  for (int i = 3 * size / 4; i < 4 * size / 4; i++) {
    pattern[i] = 0xffffffffU;
  }
}

static int checkErrors1(unsigned int* result, int start, int end,
                        const char* voteType) {
  int sum = 0;
  for (int i = start; i < end; i++) {
    sum += static_cast<int>(result[i]);
  }

  if (sum > 0) {
    std::printf("\t<%s>[%d - %d] = ", voteType, start, end - 1);
    for (int i = start; i < end; i++) {
      std::printf("%u", result[i]);
    }
    std::printf("%d values FAILED\n", sum);
  }
  return sum > 0;
}

static int checkErrors2(unsigned int* result, int start, int end, int warp_size,
                        const char* voteType) {
  int sum = 0;
  for (int i = start; i < end; i++) {
    sum += static_cast<int>(result[i]);
  }

  if (sum != warp_size) {
    std::printf("\t<%s>[%d - %d] = ", voteType, start, end - 1);
    for (int i = start; i < end; i++) {
      std::printf("%u", result[i]);
    }
    std::printf(" - FAILED\n");
  }
  return sum != warp_size;
}

static int checkResultsVoteAnyKernel1(unsigned int* result, int warp_size) {
  int error_count = 0;
  error_count += checkErrors1(result, 0, VOTE_DATA_GROUP * warp_size / 4,
                              "Vote.Any");
  error_count += checkErrors2(result, VOTE_DATA_GROUP * warp_size / 4,
                              2 * VOTE_DATA_GROUP * warp_size / 4, warp_size,
                              "Vote.Any");
  error_count += checkErrors2(result, 2 * VOTE_DATA_GROUP * warp_size / 4,
                              3 * VOTE_DATA_GROUP * warp_size / 4, warp_size,
                              "Vote.Any");
  error_count += checkErrors2(result, 3 * VOTE_DATA_GROUP * warp_size / 4,
                              4 * VOTE_DATA_GROUP * warp_size / 4, warp_size,
                              "Vote.Any");
  std::printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
  return error_count;
}

static int checkResultsVoteAllKernel2(unsigned int* result, int warp_size) {
  int error_count = 0;
  error_count += checkErrors1(result, 0, VOTE_DATA_GROUP * warp_size / 4,
                              "Vote.All");
  error_count += checkErrors1(result, VOTE_DATA_GROUP * warp_size / 4,
                              2 * VOTE_DATA_GROUP * warp_size / 4,
                              "Vote.All");
  error_count += checkErrors1(result, 2 * VOTE_DATA_GROUP * warp_size / 4,
                              3 * VOTE_DATA_GROUP * warp_size / 4,
                              "Vote.All");
  error_count += checkErrors2(result, 3 * VOTE_DATA_GROUP * warp_size / 4,
                              4 * VOTE_DATA_GROUP * warp_size / 4, warp_size,
                              "Vote.All");
  std::printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
  return error_count;
}

static int checkResultsVoteAnyKernel3(const std::vector<bool>& info, int size) {
  int error_count = 0;
  for (int i = 0; i < size * 3; i++) {
    bool expected = false;
    switch (i % 3) {
      case 0:
        expected = i >= size * 1;
        break;
      case 1:
        expected = i >= size * 3 / 2;
        break;
      case 2:
        expected = i >= size * 2;
        break;
    }
    if (info[static_cast<size_t>(i)] != expected) {
      error_count++;
    }
  }
  std::printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
  return error_count;
}

static void VoteAnyKernel1(const unsigned int* input, unsigned int* result,
                           int repeat, int total_threads, int warp_size) {
  for (int r = 0; r < repeat; r++) {
    for (int warp = 0; warp < total_threads / warp_size; warp++) {
      unsigned int any = 0;
      const int base = warp * warp_size;
      for (int lane = 0; lane < warp_size; lane++) {
        any |= input[base + lane] != 0U;
      }
      for (int lane = 0; lane < warp_size; lane++) {
        result[base + lane] = any;
      }
    }
  }
}

static void VoteAllKernel2(const unsigned int* input, unsigned int* result,
                           int repeat, int total_threads, int warp_size) {
  for (int r = 0; r < repeat; r++) {
    for (int warp = 0; warp < total_threads / warp_size; warp++) {
      unsigned int all = 1;
      const int base = warp * warp_size;
      for (int lane = 0; lane < warp_size; lane++) {
        all &= input[base + lane] != 0U;
      }
      for (int lane = 0; lane < warp_size; lane++) {
        result[base + lane] = all;
      }
    }
  }
}

static void VoteAnyKernel3(std::vector<bool>& info, int warp_size, int repeat) {
  const int total_threads = warp_size * 3;
  for (int r = 0; r < repeat; r++) {
    for (int tx = 0; tx < total_threads; tx++) {
      const int warp = tx / warp_size;
      bool any = false;
      bool all = true;
      for (int lane = 0; lane < warp_size; lane++) {
        const int peer = warp * warp_size + lane;
        const bool pred = peer >= (warp_size * 3) / 2;
        any = any || pred;
        all = all && pred;
      }

      const size_t offs = static_cast<size_t>(tx) * 3U;
      info[offs] = any;
      info[offs + 1U] = tx >= (warp_size * 3) / 2;
      if (all) {
        info[offs + 2U] = true;
      }
    }
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) {
    std::fprintf(stderr, "repeat must be positive\n");
    return 1;
  }

  int error_count[3] = {0, 0, 0};
  const int warp_size = 32;
  const int total_threads = VOTE_DATA_GROUP * warp_size;
  std::vector<unsigned int> input(total_threads);
  std::vector<unsigned int> result(total_threads);
  genVoteTestPattern(input.data(), total_threads);

  std::printf("\tRunning <<Vote.Any>> kernel1 ...\n");
  VoteAnyKernel1(input.data(), result.data(), repeat, total_threads, warp_size);
  auto start = std::chrono::steady_clock::now();
  VoteAnyKernel1(input.data(), result.data(), repeat, total_threads, warp_size);
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("\tkernel execution time: %f (s)\n", time * 1e-9f);
  error_count[0] += checkResultsVoteAnyKernel1(result.data(), warp_size);

  std::printf("\tRunning <<Vote.All>> kernel2 ...\n");
  VoteAllKernel2(input.data(), result.data(), repeat, total_threads, warp_size);
  start = std::chrono::steady_clock::now();
  VoteAllKernel2(input.data(), result.data(), repeat, total_threads, warp_size);
  end = std::chrono::steady_clock::now();
  time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("\tkernel execution time: %f (s)\n", time * 1e-9f);
  error_count[1] += checkResultsVoteAllKernel2(result.data(), warp_size);

  std::vector<bool> info(static_cast<size_t>(warp_size) * 3U * 3U, false);
  VoteAnyKernel3(info, warp_size, repeat);
  std::fill(info.begin(), info.end(), false);

  std::printf("\tRunning <<Vote.Any>> kernel3 ...\n");
  start = std::chrono::steady_clock::now();
  VoteAnyKernel3(info, warp_size, repeat);
  end = std::chrono::steady_clock::now();
  time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("\tkernel execution time: %f (s)\n", time * 1e-9f);
  error_count[2] = checkResultsVoteAnyKernel3(info, warp_size * 3);

  return (error_count[0] == 0 && error_count[1] == 0 && error_count[2] == 0)
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}
