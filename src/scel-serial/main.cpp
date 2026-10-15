#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cerrno>
#include <climits>
#include <stdexcept>
#include <vector>
#include "kernel.h"
#include "capture.h"

#include "reference.h"


static int positive(const char* text) {
  errno=0;char* end;
  long value=std::strtol(text,&end,10);
  if(errno || !*text || *end || value<=0 || value>INT_MAX)
    throw std::runtime_error("invalid positive integer argument");
  return int(value);
}
int main(int argc, char *argv[]) try {
  if (argc != 4) {
    std::printf("Usage: %s <outer size> <inner_size> <repeat>\n", argv[0]);
    return 1;
  }

  const int outer_size = positive(argv[1]);
  const int inner_size = positive(argv[2]);
  const int repeat = positive(argv[3]);
  if((uint64_t(outer_size)+1)*uint64_t(inner_size)>uint64_t(INT_MAX)/sizeof(float))
    throw std::runtime_error("source signed index/byte-size range exceeded");

  int input_size = (outer_size + 1) * inner_size;
  int output_size = outer_size;

  std::default_random_engine generator(123);
  std::normal_distribution<float> distribution(0.0f, 1.0f);

  Capture evidence(outer_size,inner_size,repeat);
  std::vector<float> storage1(input_size),storage2(input_size),storage3(output_size),storage4(output_size);
  float *logits=storage1.data(), *targets=storage2.data(), *out=storage3.data(), *ref=storage4.data();

  for (int i = 0; i < input_size; i++) {
    logits[i] = distribution(generator);
    targets[i] = distribution(generator) + 1.0f;
  }
  evidence.inputs(logits,targets,input_size);

  bool ok = true;
  for (int unjoined_lr_loss = 0; unjoined_lr_loss <= 1; unjoined_lr_loss++) {
    int logD = (unjoined_lr_loss == 0) ? 1 : 0;
    for (int logD_trick = 0; logD_trick <= logD; logD_trick++) {
      auto start = std::chrono::steady_clock::now();
      for (int r = 0; r < repeat; r++) {
        SigmoidCrossEntropyWithLogitsKernel(outer_size, inner_size, logD_trick,
                                            unjoined_lr_loss, logits, targets,
                                            out);
      }
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::printf("Average execution time of SigmoidCrossEntropyWithLogits kernel: %f (us)\n",
                  (time * 1e-3f) / repeat);

      evidence.output(logD_trick,unjoined_lr_loss,out,output_size);
      source_cpu::reference(outer_size, inner_size, logD_trick, unjoined_lr_loss, logits,
                targets, ref);
      for (int i = 0; i < output_size; i++) {
        if (!std::isfinite(ref[i]) || !std::isfinite(out[i]) || std::fabs(ref[i] - out[i]) > 1e-3f) {
          ok = false;
          break;
        }
      }
    }
  }

  std::printf("%s\n", ok ? "PASS" : "FAIL");
  evidence.finish();

  return ok ? 0 : 2;
} catch(const std::exception& e) {
  std::fprintf(stderr,"scel: %s\n",e.what());return 1;
}
