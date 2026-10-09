#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

template <typename scalar_t>
void dwconv2d_forward(const int m, const int n, const int input_channels,
                      const int H, const int W, const int kH, const int kW,
                      const int repeat, const int padH = 1,
                      const int padW = 1, const int strideH = 1,
                      const int strideW = 1, const int dilateH = 1,
                      const int dilateW = 1) {
  const int output_channels = input_channels * m;
  const int weight_size = output_channels * kH * kW;
  const int input_size = n * input_channels * H * W;
  const int bias_size = output_channels;

  const int outputHeight = (H + 2 * padH - (dilateH * (kH - 1) + 1)) / strideH + 1;
  const int outputWidth = (W + 2 * padW - (dilateW * (kW - 1) + 1)) / strideW + 1;
  const int output_size = n * output_channels * outputHeight * outputWidth;

  std::vector<scalar_t> input(input_size);
  std::vector<scalar_t> weight(weight_size);
  std::vector<scalar_t> bias(bias_size);
  std::vector<scalar_t> output(output_size);

  srand(123);
  for (int i = 0; i < input_size; i++) input[i] = rand() / (float)RAND_MAX;
  for (int i = 0; i < weight_size; i++) weight[i] = rand() / (float)RAND_MAX;
  for (int i = 0; i < bias_size; i++) bias[i] = rand() / (float)RAND_MAX;

  auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < repeat; ++iter) {
    for (int linearIndex = 0; linearIndex < output_size; ++linearIndex) {
      int indtmp1 = linearIndex / outputWidth;
      const int ow = linearIndex - indtmp1 * outputWidth;
      int indtmp2 = indtmp1 / outputHeight;
      const int oh = indtmp1 - indtmp2 * outputHeight;
      indtmp1 = indtmp2;
      indtmp2 = indtmp1 / output_channels;
      const int oc = indtmp1 - indtmp2 * output_channels;
      const int batch = indtmp2;

      int inputChannel = oc;
      int inputChannels = output_channels;
      if (m != 1) {
        inputChannel /= m;
        inputChannels /= m;
      }

      scalar_t value = bias[oc];
      int weightOffset = oc * kH * kW;
      const int inputBase = (batch * inputChannels + inputChannel) * H * W;
      for (int kh = 0; kh < kH; ++kh) {
        for (int kw = 0; kw < kW; ++kw) {
          const int ih = -padH + oh * strideH + kh * dilateH;
          const int iw = -padW + ow * strideW + kw * dilateW;
          if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
            value += weight[weightOffset] * input[inputBase + ih * W + iw];
          }
          ++weightOffset;
        }
      }
      output[linearIndex] = value;
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  printf("Average execution time of dwconv2d_forward kernel: %f (ms)\n",
         time * 1e-6f / repeat);

  scalar_t sum = 0;
  for (int i = 0; i < output_size; i++) sum += output[i];
  printf("Checksum = %f\n", sum / output_size);
}

int main(int argc, char *argv[]) {
  if (argc != 6) {
    printf("Usage: %s <batch size> <number of input channels> ", argv[0]);
    printf("<input height> <input width> <repeat>\n");
    return 1;
  }

  const int n = atoi(argv[1]);
  const int c = atoi(argv[2]);
  const int h = atoi(argv[3]);
  const int w = atoi(argv[4]);
  const int repeat = atoi(argv[5]);

  for (int m = 1; m <= 4; m = m + 1) {
    for (int k = 1; k <= 5; k = k + 2) {
      printf("batch = %d, input channel = %d, height = %d, width = %d, ", n, c,
             h, w);
      printf("kernel size = %d, output channel = %d\n", k, m * c);
      dwconv2d_forward<float>(m, n, c, h, w, k, k, repeat);
    }
  }

  return 0;
}
