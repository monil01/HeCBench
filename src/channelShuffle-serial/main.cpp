#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void channel_shuffle_nchw_kernel(int n_batches, int groups, int group_channels,
                                        int spatial, const float* x, float* y) {
  const int channels = groups * group_channels;
  for (int n = 0; n < n_batches; n++) {
    for (int c = 0; c < channels; c++) {
      for (int s = 0; s < spatial; s++) {
        y[(n * channels + c) * spatial + s] =
            x[(n * channels + (c % groups) * group_channels + c / groups) * spatial + s];
      }
    }
  }
}

static void channel_shuffle_nhwc_kernel(int outer, int groups, int group_channels,
                                        const float* x, float* y) {
  const int channels = groups * group_channels;
  for (int o = 0; o < outer; o++) {
    for (int i = 0; i < channels; i++) {
      y[o * channels + i] =
          x[o * channels + (i % groups) * group_channels + i / groups];
    }
  }
}

static bool channel_shuffle_nchw(float* x, int n, int c, int g, int numel,
                                 float* y, long& time, int repeat) {
  if (c % g != 0 || numel < n * c) {
    return false;
  }
  const int group_channels = c / g;
  const int spatial = numel / (n * c);
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    channel_shuffle_nchw_kernel(n, g, group_channels, spatial, x, y);
  }
  auto end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return true;
}

static bool channel_shuffle_nhwc(float* x, int n, int c, int g, int numel,
                                 float* y, long& time, int repeat) {
  if (c % g != 0 || numel < n * c) {
    return false;
  }
  const int group_channels = c / g;
  const int spatial = numel / (n * c);
  const int outer = n * spatial;
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    channel_shuffle_nhwc_kernel(outer, g, group_channels, x, y);
  }
  auto end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return true;
}

static void channel_shuffle_nchw_ref(float* x, int n, int c, int g, int numel,
                                     float* y) {
  const int group_channels = c / g;
  const int spatial = numel / (n * c);
  channel_shuffle_nchw_kernel(n, g, group_channels, spatial, x, y);
}

static void channel_shuffle_nhwc_ref(float* x, int n, int c, int g, int numel,
                                     float* y) {
  const int group_channels = c / g;
  const int spatial = numel / (n * c);
  channel_shuffle_nhwc_kernel(n * spatial, g, group_channels, x, y);
}

int main(int argc, char* argv[]) {
  if (argc != 5) {
    std::printf("Usage: %s <group size> <width> <height> <repeat>\n", argv[0]);
    return 1;
  }

  const int groups = std::atoi(argv[1]);
  const int width = std::atoi(argv[2]);
  const int height = std::atoi(argv[3]);
  const int repeat = std::atoi(argv[4]);
  long time = 0;
  int failures = 0;

  for (int n = 1; n <= 64; n *= 4) {
    for (int c = 32; c <= 512; c *= 4) {
      std::printf("\n(N=%d C=%d W=%d H=%d)\n", n, c, width, height);

      const int numel = n * c * width * height;
      const size_t bytes = static_cast<size_t>(numel) * sizeof(float);
      float* x = static_cast<float*>(std::malloc(bytes));
      float* y = static_cast<float*>(std::malloc(bytes));
      float* y_ref = static_cast<float*>(std::malloc(bytes));
      if (!x || !y || !y_ref) {
        std::fprintf(stderr, "Allocation failed\n");
        return 1;
      }

      for (int i = 0; i < numel; i++) {
        x[i] = static_cast<float>(i) / numel;
      }

      channel_shuffle_nhwc(x, n, c, groups, numel, y, time, repeat);
      channel_shuffle_nhwc_ref(x, n, c, groups, numel, y_ref);
      if (std::memcmp(y, y_ref, bytes)) {
        failures++;
        std::printf("Failed to pass channel shuffle (NHWC) check\n");
      } else {
        std::printf("Average time of channel shuffle (NHWC): %f (ms)\n",
                    (time * 1e-6f) / repeat);
      }

      channel_shuffle_nchw(x, n, c, groups, numel, y, time, repeat);
      channel_shuffle_nchw_ref(x, n, c, groups, numel, y_ref);
      if (std::memcmp(y, y_ref, bytes)) {
        failures++;
        std::printf("Failed to pass channel shuffle (NCHW) check\n");
      } else {
        std::printf("Average time of channel shuffle (NCHW): %f (ms)\n",
                    (time * 1e-6f) / repeat);
      }

      std::free(x);
      std::free(y);
      std::free(y_ref);
    }
  }

  std::printf("%s\n", failures ? "FAIL" : "PASS");
  return failures ? 2 : 0;
}
