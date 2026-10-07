#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static long long size_from_dim(int k, const std::vector<int> &dims)
{
  long long r = 1;
  for (int i = k; i < (int)dims.size(); i++) {
    r *= dims[i];
  }
  return r;
}

static long long size_to_dim(int k, const std::vector<int> &dims)
{
  long long r = 1;
  for (int i = 0; i < k; i++) {
    r *= dims[i];
  }
  return r;
}

static float sigmoid(float x)
{
  if (x >= 0.f) {
    return 1.f / (1.f + std::exp(-x));
  }
  float exp_x = std::exp(x);
  return exp_x / (1.f + exp_x);
}

static void ComputeGlu(int M, int split_dim, int N, const float *Xdata, float *Ydata)
{
  const int yStride = split_dim * N;
  const int xStride = 2 * yStride;
  for (int i = 0; i < M; ++i) {
    const int idx = i * xStride;
    const int idy = i * yStride;
    for (int j = 0; j < split_dim; ++j) {
      const int jN = j * N;
      const int jdx1 = idx + jN;
      const int jdx2 = idx + (j + split_dim) * N;
      const int jdy = idy + jN;
      for (int k = 0; k < N; ++k) {
        const float x1 = Xdata[jdx1 + k];
        const float x2 = Xdata[jdx2 + k];
        Ydata[jdy + k] = x1 * sigmoid(x2);
      }
    }
  }
}

static void glu_kernel_serial(int M, int split_dim_size, int N,
                              const float *Xdata, float *Ydata)
{
  const int total = M * split_dim_size * N;
  const int xOffset = 2 * split_dim_size * N;
  const int yOffset = split_dim_size * N;
  for (int index = 0; index < total; index++) {
    const int i = index / split_dim_size / N;
    const int j = index / N % split_dim_size;
    const int k = index % N;
    const float x1 = Xdata[i * xOffset + j * N + k];
    const float x2 = Xdata[i * xOffset + (j + split_dim_size) * N + k];
    Ydata[i * yOffset + j * N + k] = x1 * (1.f / (1.f + std::exp(-x2)));
  }
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    std::printf("Usage: %s <number of dimensions> <size of each dimension> <repeat>\n", argv[0]);
    return 1;
  }

  const int ndims = std::atoi(argv[1]);
  const int dim_size = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (ndims <= 0 || dim_size <= 0 || repeat <= 0) {
    std::printf("Invalid arguments\n");
    return 1;
  }

  std::vector<int> Xshape;
  for (int i = 0; i < ndims; i++) {
    Xshape.push_back(dim_size);
  }
  std::vector<int> Yshape = Xshape;

  std::printf("Shape of input tensor: ( ");
  for (int i = 0; i < ndims; i++) {
    std::printf("%d ", Xshape[i]);
  }
  std::printf(")\n");

  long long nelems = size_from_dim(0, Xshape);
  std::vector<float> X((size_t)nelems);
  std::vector<float> Y((size_t)nelems);
  std::vector<float> Y_ref((size_t)nelems);

  std::default_random_engine generator(123);
  std::uniform_real_distribution<float> distribution(-6.f, 6.f);
  for (long long i = 0; i < nelems; i++) {
    X[(size_t)i] = distribution(generator);
  }

  for (int input_dim = -1; input_dim < 3 * (ndims - 1); input_dim++) {
    const int split_index = (input_dim == -1) ? ndims - 1 : (input_dim % ndims);

    if (Yshape[split_index] % 2 != 0) {
      std::printf("Split dimension %d should be divided by two. Skip\n", Yshape[split_index]);
      continue;
    }

    const int split_dim_size = Yshape[split_index] / 2;
    const int m = (int)size_to_dim(split_index, Xshape);
    const int n = (int)size_from_dim(split_index + 1, Xshape);

    ComputeGlu(m, split_dim_size, n, X.data(), Y_ref.data());

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++) {
      glu_kernel_serial(m, split_dim_size, n, X.data(), Y.data());
    }
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::printf("Average execution time of GLU kernel (split dimension = %d): %f (us)\n",
                split_index, (time * 1e-3) / repeat);

    bool ok = true;
    for (long long i = 0; i < nelems / 2; i++) {
      if (std::fabs(Y[(size_t)i] - Y_ref[(size_t)i]) > 1e-3f) {
        ok = false;
        break;
      }
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    if (!ok) return 1;
  }

  return 0;
}
