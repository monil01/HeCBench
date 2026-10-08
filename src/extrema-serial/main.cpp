#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static void clip_plus(bool clip, int n, int& plus) {
  if (plus >= n) plus = clip ? n - 1 : plus - n;
}

static void clip_minus(bool clip, int n, int& minus) {
  if (minus < 0) minus = clip ? 0 : minus + n;
}

template <typename T>
static void cpu_relextrema_1D(int n, int order, bool clip, const T* inp, bool* results) {
  for (int tid = 0; tid < n; tid++) {
    const T data = inp[tid];
    bool temp = true;
    for (int o = 1; o <= order; o++) {
      int plus = tid + o;
      int minus = tid - o;
      clip_plus(clip, n, plus);
      clip_minus(clip, n, minus);
      temp &= data > inp[plus];
      temp &= data >= inp[minus];
    }
    results[tid] = temp;
  }
}

template <typename T>
static void cpu_relextrema_2D(int in_x, int in_y, int order, bool clip, int axis,
                              const T* inp, bool* results) {
  for (int tx = 0; tx < in_y; tx++) {
    for (int ty = 0; ty < in_x; ty++) {
      int tid = tx * in_x + ty;
      const T data = inp[tid];
      bool temp = true;
      for (int o = 1; o <= order; o++) {
        int plus;
        int minus;
        if (axis == 0) {
          plus = tx + o;
          minus = tx - o;
          clip_plus(clip, in_y, plus);
          clip_minus(clip, in_y, minus);
          plus = plus * in_x + ty;
          minus = minus * in_x + ty;
        } else {
          plus = ty + o;
          minus = ty - o;
          clip_plus(clip, in_x, plus);
          clip_minus(clip, in_x, minus);
          plus = tx * in_x + plus;
          minus = tx * in_x + minus;
        }
        temp &= data > inp[plus];
        temp &= data >= inp[minus];
      }
      results[tid] = temp;
    }
  }
}

template <typename T>
static long test_1D(int length, int order, bool clip, int repeat, const char* type) {
  T* inp = (T*)std::malloc((size_t)length * sizeof(T));
  bool* cpu_r = (bool*)std::malloc((size_t)length * sizeof(bool));
  bool* serial_r = (bool*)std::malloc((size_t)length * sizeof(bool));
  if (!inp || !cpu_r || !serial_r) std::exit(1);
  for (int i = 0; i < length; i++) inp[i] = (T)(std::rand() % length);

  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    cpu_relextrema_1D(length, order, clip, inp, serial_r);
  }
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average 1D kernel (type = %s, order = %d, clip = %d) execution time %f (s)\n",
              type, order, clip, (time * 1e-9f) / repeat);

  cpu_relextrema_1D(length, order, clip, inp, cpu_r);
  int error = 0;
  for (int i = 0; i < length; i++) {
    if (cpu_r[i] != serial_r[i]) {
      error = 1;
      break;
    }
  }
  if (error) std::printf("1D test: FAILED\n");
  std::free(inp); std::free(cpu_r); std::free(serial_r);
  return error ? -time : time;
}

template <typename T>
static long test_2D(int length_x, int length_y, int order, bool clip, int axis,
                    int repeat, const char* type) {
  const int length = length_x * length_y;
  T* inp = (T*)std::malloc((size_t)length * sizeof(T));
  bool* cpu_r = (bool*)std::malloc((size_t)length * sizeof(bool));
  bool* serial_r = (bool*)std::malloc((size_t)length * sizeof(bool));
  if (!inp || !cpu_r || !serial_r) std::exit(1);
  for (int i = 0; i < length; i++) inp[i] = (T)(std::rand() % length);

  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; n++) {
    cpu_relextrema_2D(length_x, length_y, order, clip, axis, inp, serial_r);
  }
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average 2D kernel (type = %s, order = %d, clip = %d, axis = %d) execution time %f (s)\n",
              type, order, clip, axis, (time * 1e-9f) / repeat);

  cpu_relextrema_2D(length_x, length_y, order, clip, axis, inp, cpu_r);
  int error = 0;
  for (int i = 0; i < length; i++) {
    if (cpu_r[i] != serial_r[i]) {
      error = 1;
      break;
    }
  }
  if (error) std::printf("2D test: FAILED\n");
  std::free(inp); std::free(cpu_r); std::free(serial_r);
  return error ? -time : time;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    std::printf("Usage ./%s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);
  const int length_1d = 20000;
  const int length_x = 200;
  const int length_y = 200;
  long time = 0;
  bool ok = true;
  for (int order = 1; order <= 128; order *= 2) {
    long t = 0;
    t += test_1D<int>(length_1d, order, true, repeat, "int");
    t += test_1D<long>(length_1d, order, true, repeat, "long");
    t += test_1D<float>(length_1d, order, true, repeat, "float");
    t += test_1D<double>(length_1d, order, true, repeat, "double");
    if (t < 0) ok = false;
    time += std::labs(t);
  }
  for (int order = 1; order <= 128; order *= 2) {
    long t = 0;
    t += test_2D<int>(length_x, length_y, order, true, 1, repeat, "int");
    t += test_2D<long>(length_x, length_y, order, true, 1, repeat, "long");
    t += test_2D<float>(length_x, length_y, order, true, 1, repeat, "float");
    t += test_2D<double>(length_x, length_y, order, true, 1, repeat, "double");
    if (t < 0) ok = false;
    time += std::labs(t);
  }
  for (int order = 1; order <= 128; order *= 2) {
    long t = 0;
    t += test_2D<int>(length_x, length_y, order, true, 0, repeat, "int");
    t += test_2D<long>(length_x, length_y, order, true, 0, repeat, "long");
    t += test_2D<float>(length_x, length_y, order, true, 0, repeat, "float");
    t += test_2D<double>(length_x, length_y, order, true, 0, repeat, "double");
    if (t < 0) ok = false;
    time += std::labs(t);
  }
  std::printf("\n-----------------------------------------------\n");
  std::printf("Total kernel execution time: %lf (s)", time * 1e-9);
  std::printf("\n-----------------------------------------------\n");
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
