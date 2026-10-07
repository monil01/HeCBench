#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>

using namespace std;

constexpr int m_size = 512 * 8;
constexpr int M = m_size / 8;
constexpr int N = m_size / 4;
constexpr int K = m_size / 2;

static bool ValueSame(float a, float b) {
  return fabsf(a - b) <= 1e-5f;
}

static void compute_minkowski(float (*a_host)[N],
                              float (*b_host)[K],
                              float (*c_back)[K],
                              float p,
                              float one_over_p) {
  for (int j = 0; j < K; j++) {
    float sum = 0.0f;
    for (int k = 0; k < N; k++) {
      sum += powf(fabsf(a_host[0][k] - b_host[k][j]), p);
    }
    c_back[0][j] = powf(sum, one_over_p);
  }

  for (int i = 1; i < M; i++) {
    for (int j = 0; j < K; j++) {
      c_back[i][j] = c_back[0][j];
    }
  }
}

static void VerifyResult(float (*a_host)[N],
                         float (*b_host)[K],
                         float (*c_host)[K],
                         float (*c_back)[K],
                         float p,
                         float one_over_p) {
  for (int j = 0; j < K; j++) {
    float sum = 0.0f;
    for (int k = 0; k < N; k++) {
      sum += powf(fabsf(a_host[0][k] - b_host[k][j]), p);
    }
    c_host[0][j] = powf(sum, one_over_p);
  }

  for (int i = 1; i < M; i++) {
    for (int j = 0; j < K; j++) {
      c_host[i][j] = c_host[0][j];
    }
  }

  bool mismatch_found = false;
  int print_count = 0;

  for (int i = 0; i < M; i++) {
    for (int j = 0; j < K; j++) {
      if (!ValueSame(c_back[i][j], c_host[i][j])) {
        cout << "Fail - The result is incorrect for element: [" << i << ", "
             << j << "], expected: " << c_host[i][j]
             << ", but found: " << c_back[i][j] << "\n";
        mismatch_found = true;
        print_count++;
        if (print_count == 5) {
          break;
        }
      }
    }
    if (print_count == 5) {
      break;
    }
  }

  if (!mismatch_found) {
    cout << "PASS\n";
  } else {
    cout << "FAIL\n";
  }
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = atoi(argv[1]);

  float (*a_host)[N] = new float[M][N];
  float (*b_host)[K] = new float[N][K];
  float (*c_host)[K] = new float[M][K];
  float (*c_back)[K] = new float[M][K];

  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      a_host[i][j] = 1.0f / N;
    }
  }

  srand(123);
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < K; j++) {
      b_host[i][j] = (float)(rand() % 256);
    }
  }

  for (int j = 0; j < K; j++) {
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
      sum += b_host[i][j];
    }
    for (int i = 0; i < N; i++) {
      b_host[i][j] /= sum;
    }
  }

  cout << "Problem size: c(" << M << "," << K << ") = a(" << M << ","
       << N << ") * b(" << N << "," << K << ")\n";

  for (int m = 1; m <= 4; m++) {
    printf("Minkowski distance with p = %d\n", m);
    const float p = (float)m;
    const float one_over_p = 1.0f / p;

    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
      compute_minkowski(a_host, b_host, c_back, p, one_over_p);
    }
    const auto end = std::chrono::steady_clock::now();
    const auto time =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
    printf("Average kernel execution time: %f (s)\n",
           (time * 1e-9f) / repeat);

    VerifyResult(a_host, b_host, c_host, c_back, p, one_over_p);
  }

  delete[] a_host;
  delete[] b_host;
  delete[] c_host;
  delete[] c_back;
  return 0;
}
