#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <random>

template <typename scalar_t, typename accscalar_t, typename index_t>
static void reference(scalar_t* output, scalar_t* total_weight,
                      const scalar_t* input, const index_t* target,
                      const scalar_t* weights, bool size_average,
                      int64_t nframe, int64_t kdim, int64_t ignore_index) {
  accscalar_t output_acc = 0;
  accscalar_t total_weight_acc = 0;
  for (int64_t i = 0; i < nframe; i++) {
    index_t t = target[i];
    if (t != ignore_index) {
      scalar_t cur_weight = weights ? weights[t] : static_cast<scalar_t>(1);
      output_acc -= static_cast<accscalar_t>(input[i * kdim + t] * cur_weight);
      total_weight_acc += static_cast<accscalar_t>(cur_weight);
    }
  }
  *total_weight = static_cast<scalar_t>(total_weight_acc);
  *output = size_average ? static_cast<scalar_t>(output_acc / total_weight_acc)
                         : static_cast<scalar_t>(output_acc);
}

template <typename scalar_t, typename accscalar_t, typename index_t, int NLL_LOSS_THREADS>
static void nll_loss_forward_reduce2d_kernel(scalar_t* output, scalar_t* total_weight,
                                             const scalar_t* input, const index_t* target,
                                             const scalar_t* weights, bool size_average,
                                             int64_t nframe, int64_t kdim,
                                             int64_t ignore_index) {
  accscalar_t sm_inputs[NLL_LOSS_THREADS];
  accscalar_t acc_weight[NLL_LOSS_THREADS];
  for (int tid = 0; tid < NLL_LOSS_THREADS; tid++) {
    sm_inputs[tid] = 0;
    acc_weight[tid] = 0;
    for (int64_t i = tid; i < nframe; i += NLL_LOSS_THREADS) {
      index_t t = target[i];
      if (t != ignore_index) {
        scalar_t cur_weight = weights ? weights[t] : static_cast<scalar_t>(1);
        sm_inputs[tid] -= static_cast<accscalar_t>(input[i * kdim + t] * cur_weight);
        acc_weight[tid] += static_cast<accscalar_t>(cur_weight);
      }
    }
  }
  accscalar_t output_acc = 0;
  accscalar_t total_weight_acc = 0;
  for (int i = 0; i < NLL_LOSS_THREADS; ++i) {
    output_acc += sm_inputs[i];
    total_weight_acc += acc_weight[i];
  }
  *total_weight = static_cast<scalar_t>(total_weight_acc);
  *output = size_average ? static_cast<scalar_t>(output_acc / total_weight_acc)
                         : static_cast<scalar_t>(output_acc);
}

template <typename scalar_t, typename index_t, int THREADS>
static void eval(int64_t nframe, int64_t n_classes, bool size_average,
                 int64_t ignore_index, scalar_t r_output, scalar_t r_total_weight,
                 scalar_t* h_input, scalar_t* h_weights, index_t* h_target,
                 int repeat) {
  scalar_t h_output[1];
  scalar_t h_total_weight[1];
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    nll_loss_forward_reduce2d_kernel<scalar_t, scalar_t, index_t, THREADS>(
        h_output, h_total_weight, h_input, h_target, h_weights, size_average,
        nframe, n_classes, ignore_index);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("\nThread block size: %d\n", THREADS);
  std::printf("Average execution time of nll loss forward kernel: %f (us)\n",
              (time * 1e-3f) / repeat);
  bool ok = true;
  if (std::fabs(h_output[0] - r_output) > 1e-1 ||
      std::fabs(h_total_weight[0] - r_total_weight) > 1e-1) {
    std::printf("%f %f %f %f\n", (float)h_output[0], (float)r_output,
                (float)h_total_weight[0], (float)r_total_weight);
    ok = false;
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
}

template <typename scalar_t, typename index_t>
static void driver(char** argv) {
  const int64_t nframe = std::atol(argv[1]);
  const int64_t n_classes = std::atol(argv[2]);
  const int repeat = std::atoi(argv[3]);
  const int64_t input_size = nframe * n_classes;
  scalar_t* h_input = (scalar_t*)std::malloc((size_t)input_size * sizeof(scalar_t));
  scalar_t* h_weights = (scalar_t*)std::malloc((size_t)nframe * sizeof(scalar_t));
  index_t* h_target = (index_t*)std::malloc((size_t)nframe * sizeof(index_t));
  if (!h_input || !h_weights || !h_target) std::exit(1);

  std::default_random_engine g(123);
  std::uniform_real_distribution<scalar_t> d1(-1, 1);
  std::uniform_int_distribution<index_t> d2(0, n_classes - 1);
  std::printf("Initialization of input data may take a while..\n");
  for (int64_t i = 0; i < input_size; i++) h_input[i] = d1(g);
  for (int64_t i = 0; i < nframe; i++) h_weights[i] = d1(g);
  for (int64_t i = 0; i < nframe; i++) h_target[i] = d2(g);

  const bool size_average = true;
  const int64_t ignore_index = n_classes / 2;
  scalar_t r_output, r_total_weight;
  reference<scalar_t, scalar_t, index_t>(&r_output, &r_total_weight, h_input,
      h_target, h_weights, size_average, nframe, n_classes, ignore_index);
  eval<scalar_t, index_t, 64>(nframe, n_classes, size_average, ignore_index, r_output, r_total_weight, h_input, h_weights, h_target, repeat);
  eval<scalar_t, index_t, 128>(nframe, n_classes, size_average, ignore_index, r_output, r_total_weight, h_input, h_weights, h_target, repeat);
  eval<scalar_t, index_t, 256>(nframe, n_classes, size_average, ignore_index, r_output, r_total_weight, h_input, h_weights, h_target, repeat);
  eval<scalar_t, index_t, 512>(nframe, n_classes, size_average, ignore_index, r_output, r_total_weight, h_input, h_weights, h_target, repeat);
  eval<scalar_t, index_t, 1024>(nframe, n_classes, size_average, ignore_index, r_output, r_total_weight, h_input, h_weights, h_target, repeat);
  std::free(h_input); std::free(h_target); std::free(h_weights);
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::printf("Usage: %s <minibatch size> <number of classes> <repeat>\n", argv[0]);
    return 1;
  }
  std::printf("=========== Data type is FP32 ==========\n");
  driver<float, int>(argv);
  return 0;
}
