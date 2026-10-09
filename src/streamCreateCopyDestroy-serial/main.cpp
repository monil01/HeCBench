#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

static constexpr size_t BufSize = 0x1000;
static constexpr size_t Iterations = 0x100;
static constexpr size_t TotalStreams = 4;
static constexpr size_t TotalBufs = 4;

class PerfStreamCreateCopyDestroy {
 private:
  unsigned int numBuffers_ = 0;
  unsigned int numStreams_ = 0;
  const size_t totalStreams_[TotalStreams] = {1, 2, 4, 8};
  const size_t totalBuffers_[TotalBufs] = {1, 100, 1000, 5000};

 public:
  void run_baseline(unsigned int testNumber);
  void run_stream(unsigned int testNumber);
};

void PerfStreamCreateCopyDestroy::run_stream(unsigned int testNumber) {
  numStreams_ = totalStreams_[testNumber % TotalStreams];
  const size_t iter =
      Iterations / (numStreams_ * (static_cast<size_t>(1) << (testNumber / TotalBufs + 1)));

  numBuffers_ = totalBuffers_[testNumber / TotalBufs];
  std::vector<std::vector<float>> buffers(numBuffers_, std::vector<float>(BufSize));
  std::vector<float> host(BufSize);
  for (size_t i = 0; i < BufSize; ++i) host[i] = 1.618f + static_cast<float>(i);

  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < iter; ++i) {
    for (size_t s = 0; s < numStreams_; ++s) {
      std::vector<int> stream_token(1, static_cast<int>(s));
      for (size_t b = 0; b < numBuffers_; ++b) {
        std::copy(host.begin(), host.end(), buffers[b].begin());
      }
    }
  }
  const auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> diff = end - start;
  const auto time = static_cast<float>(diff.count() * 1000 / (iter * numStreams_));

  std::cout << "[Stream] Create+Copy+Synchronize+Destroy time for " << numStreams_
            << " streams and " << std::setw(4) << numBuffers_ << " buffers "
            << " and " << std::setw(4) << iter << " iterations " << time
            << " (ms) " << std::endl;
}

void PerfStreamCreateCopyDestroy::run_baseline(unsigned int testNumber) {
  numStreams_ = totalStreams_[testNumber % TotalStreams];
  const size_t iter =
      Iterations / (numStreams_ * (static_cast<size_t>(1) << (testNumber / TotalBufs + 1)));

  numBuffers_ = totalBuffers_[testNumber / TotalBufs];
  std::vector<std::vector<float>> buffers(numBuffers_, std::vector<float>(BufSize));
  std::vector<float> host(BufSize);
  for (size_t i = 0; i < BufSize; ++i) host[i] = 1.618f + static_cast<float>(i);

  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < iter; ++i) {
    for (size_t s = 0; s < numStreams_; ++s) {
      for (size_t b = 0; b < numBuffers_; ++b) {
        std::copy(host.begin(), host.end(), buffers[b].begin());
      }
    }
  }
  const auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> diff = end - start;
  const auto time = static_cast<float>(diff.count() * 1000 / (iter * numStreams_));

  std::cout << "[Baseline] Copy+Synchronize time for the default stream and "
            << std::setw(4) << numBuffers_ << " buffers "
            << " and " << std::setw(4) << iter << " iterations " << time
            << " (ms) " << std::endl;
}

int main() {
  PerfStreamCreateCopyDestroy streamCCD;

  streamCCD.run_baseline(0);
  for (unsigned int testCase = 0; testCase < TotalStreams * TotalBufs; ++testCase) {
    streamCCD.run_baseline(testCase);
  }

  streamCCD.run_stream(0);
  for (unsigned int testCase = 0; testCase < TotalStreams * TotalBufs; ++testCase) {
    streamCCD.run_stream(testCase);
  }

  return 0;
}
