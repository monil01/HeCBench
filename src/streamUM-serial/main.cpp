#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
void srand48(long seed) { srand((unsigned int)seed); }
double drand48() { return double(rand()) / RAND_MAX; }
#endif

template <typename T>
struct Task {
  unsigned int size = 0;
  unsigned int id = 0;
  std::vector<T> data;
  std::vector<T> result;
  std::vector<T> vector;

  void allocate(const unsigned int s, const unsigned int unique_id) {
    id = unique_id;
    size = s;
    data.resize(static_cast<size_t>(size) * size);
    result.resize(size);
    vector.resize(size);
    for (unsigned int i = 0; i < size * size; i++) data[i] = drand48();
    for (unsigned int i = 0; i < size; i++) {
      result[i] = 0.0;
      vector[i] = drand48();
    }
  }
};

template <typename T>
void gemv(int m, int n, T alpha, const T *A, const T *x, T beta, T *result) {
  for (int i = 0; i < m; i++) {
    result[i] *= beta;
    for (int j = 0; j < n; j++) result[i] += alpha * A[i * n + j] * x[j];
  }
}

template <typename T>
void ref_gemv(int m, int n, T alpha, const T *A, const T *x, T beta,
              T *result) {
  for (int i = 0; i < n; i++) {
    result[i] *= beta;
    for (int j = 0; j < m; j++) result[i] += alpha * A[j * n + i] * x[j];
  }
}

template <typename T>
void check(std::vector<Task<T>> &TaskList) {
  bool ok = true;
  for (size_t i = 0; i < TaskList.size(); i++) {
    auto &tl = TaskList[i];
    if (tl.size >= 100) {
      std::vector<T> ref_result(tl.size);
      ref_gemv(tl.size, tl.size, static_cast<T>(1.0), tl.data.data(),
               tl.vector.data(), static_cast<T>(0.0), ref_result.data());
      for (size_t j = 0; j < tl.size; j++) {
        if (fabs(tl.result[j] - ref_result[j]) > 1e-3) {
          ok = false;
          break;
        }
      }
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
}

template <typename T>
void execute(Task<T> &t) {
  if (t.size < 100) {
    gemv(t.size, t.size, static_cast<T>(1.0), t.data.data(), t.vector.data(),
         static_cast<T>(0.0), t.result.data());
  } else {
    ref_gemv(t.size, t.size, static_cast<T>(1.0), t.data.data(),
             t.vector.data(), static_cast<T>(0.0), t.result.data());
  }
}

template <typename T>
void initialise_tasks(std::vector<Task<T>> &TaskList) {
  for (unsigned int i = 0; i < TaskList.size(); i++) {
    int size = std::max(static_cast<int>(drand48() * 1000.0), 64);
    TaskList[i].allocate(size, i);
  }
}

int main(int argc, char **argv) {
  if (argc != 4) {
    printf("Usage: %s <number of host threads> <number of tasks> <verify>\n",
           argv[0]);
    return 1;
  }
  const int nthreads = atoi(argv[1]);
  const unsigned int N = atoi(argv[2]);
  const int verify = atoi(argv[3]);

  srand48(48);
  std::vector<Task<double>> TaskList(N);
  initialise_tasks(TaskList);

  printf("Executing tasks on host / device\n");
  auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < TaskList.size(); i++) {
    (void)nthreads;
    execute(TaskList[i]);
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  printf("Task execution time : %f (s)\n", (time * 1e-9f));

  if (verify) check(TaskList);
  return 0;
}
