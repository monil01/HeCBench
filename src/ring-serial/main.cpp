#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

int main(int argc, char* argv[]) {
  if (argc != 4) {
    std::printf("Usage: %s <minimum copy length> <maximum copy length> <repeat>\n",
                argv[0]);
    return 1;
  }

  const long min_len = std::atol(argv[1]);
  const long max_len = std::atol(argv[2]);
  const int repeat = std::atoi(argv[3]);
  const int num_devices = 1;

  std::printf("Device name: serial-cpu\n");
  std::printf("Warning, only one device is detected."
              "This program is supposed to execute with multiple devices.\n");

  for (long len = min_len; len <= max_len; len *= 4) {
    std::vector<int> device_buffer(len);
    std::vector<int> host_buffer(len);
    std::iota(host_buffer.begin(), host_buffer.end(), 0);

    std::memcpy(device_buffer.data(), host_buffer.data(), len * sizeof(int));
    std::memset(host_buffer.data(), 0, len * sizeof(int));

    const auto start = std::chrono::steady_clock::now();
    for (int n = 0; n < repeat; ++n) {
      std::vector<int> next_buffer = device_buffer;
      device_buffer.swap(next_buffer);
    }
    const auto end = std::chrono::steady_clock::now();
    const auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    const auto time_us = time * 1e-3 / repeat;

    std::printf("----------------------------------------------------------------\n");
    std::printf("Copy length = %ld\n", len);
    std::printf("Average total exchange time: %f (us)\n", time_us);
    std::printf("Average exchange time per device: %f (us)\n",
                time_us / num_devices);

    std::memcpy(host_buffer.data(), device_buffer.data(), len * sizeof(int));

    bool ok = true;
    for (long i = 0; i < len; ++i) {
      if (host_buffer[i] != i) {
        ok = false;
        break;
      }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
  }

  return 0;
}
