#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include "mnist.h"
#include "kernels.h"

struct Network {
  Layer input{0,0,784}, c1{25,6,3456}, s1{16,1,216}, f{216,10,10};

  void forward(const double data[28][28]) {
    input.clear(); c1.clear(); s1.clear(); f.clear();
    float image[28][28];
    for (int y = 0; y < 28; ++y)
      for (int x = 0; x < 28; ++x) image[y][x] = float(data[y][x]);
    input.setOutput(&image[0][0]);
    fp_preact_c1((float (*)[28])input.output.data(),(float (*)[24][24])c1.preact.data(),(float (*)[5][5])c1.weight.data());
    fp_bias_c1((float (*)[24][24])c1.preact.data(),c1.bias.data());
    apply_step_function(c1.preact.data(),c1.output.data(),c1.O);
    fp_preact_s1((float (*)[24][24])c1.output.data(),(float (*)[6][6])s1.preact.data(),(float (*)[4][4])s1.weight.data());
    fp_bias_s1((float (*)[6][6])s1.preact.data(),s1.bias.data());
    apply_step_function(s1.preact.data(),s1.output.data(),s1.O);
    fp_preact_f((float (*)[6][6])s1.output.data(),f.preact.data(),(float (*)[6][6][6])f.weight.data());
    fp_bias_f(f.preact.data(),f.bias.data());
    apply_step_function(f.preact.data(),f.output.data(),f.O);
  }

  float prepare_error(unsigned int label) {
    f.bp_clear(); s1.bp_clear(); c1.bp_clear();
    makeError(f.d_preact.data(),f.output.data(),label,10);
    float sum = 0.f;
    for (float value : f.d_preact) sum += value*value;
    return std::sqrt(sum);
  }

  void backward() {
    // Bias changes and gradient stages preserve the original launch order;
    // downstream weights remain unchanged until all gradients are computed.
    bp_weight_f((float (*)[6][6][6])f.d_weight.data(),f.d_preact.data(),(float (*)[6][6])s1.output.data());
    bp_bias_f(f.bias.data(),f.d_preact.data());
    bp_output_s1((float (*)[6][6])s1.d_output.data(),(float (*)[6][6][6])f.weight.data(),f.d_preact.data());
    bp_preact_s1((float (*)[6][6])s1.d_preact.data(),(float (*)[6][6])s1.d_output.data(),(float (*)[6][6])s1.preact.data());
    bp_weight_s1((float (*)[4][4])s1.d_weight.data(),(float (*)[6][6])s1.d_preact.data(),(float (*)[24][24])c1.output.data());
    bp_bias_s1(s1.bias.data(),(float (*)[6][6])s1.d_preact.data());
    bp_output_c1((float (*)[24][24])c1.d_output.data(),(float (*)[4][4])s1.weight.data(),(float (*)[6][6])s1.d_preact.data());
    bp_preact_c1((float (*)[24][24])c1.d_preact.data(),(float (*)[24][24])c1.d_output.data(),(float (*)[24][24])c1.preact.data());
    bp_weight_c1((float (*)[5][5])c1.d_weight.data(),(float (*)[24][24])c1.d_preact.data(),(float (*)[28])input.output.data());
    bp_bias_c1(c1.bias.data(),(float (*)[24][24])c1.d_preact.data());
    apply_grad(f.weight.data(),f.d_weight.data(),f.M*f.N);
    apply_grad(s1.weight.data(),s1.d_weight.data(),s1.M*s1.N);
    apply_grad(c1.weight.data(),c1.d_weight.data(),c1.M*c1.N);
  }

  unsigned int classify(const double data[28][28]) {
    forward(data);
    unsigned int maximum = 0;
    for (unsigned int i = 1; i < 10; ++i)
      if (f.output[maximum] < f.output[i]) maximum = i;
    return maximum;
  }
};

// Exactly like CUDA's four static Layers: weights consume default process
// rand() seed 1 before main calls srand(123). Do not move this after srand.
static Network network;

static void learn(int epochs, mnist_data* train, unsigned int count)
{
  std::printf("Learning\n");
  while (epochs < 0 || epochs-- > 0) {
    float error = 0.f;
    for (unsigned int i = 0; i < count; ++i) {
      network.forward(train[i].data);
      error += network.prepare_error(train[i].label);
      network.backward();
    }
    error /= count;
    std::printf("error: %e\n",error);
    if (error < threshold) {
      std::printf("Training complete, error less than threshold\n\n");
      break;
    }
  }
}

static void test(mnist_data* samples, unsigned int count)
{
  std::printf("Testing\n");
  unsigned int errors = 0;
  for (unsigned int i = 0; i < count; ++i)
    if (network.classify(samples[i].data) != samples[i].label) ++errors;
  std::printf("Error Rate: %.2lf%%\n",double(errors)/double(count)*100.);
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    std::printf("Usage: %s <data path> <iterations>\n",argv[0]);
    return 1;
  }
  char* end;
  errno = 0;
  const long epochs = std::strtol(argv[2],&end,10);
  if (errno || end == argv[2] || *end || epochs < INT_MIN || epochs > INT_MAX) {
    std::fprintf(stderr,"Invalid iterations; negative means train until threshold\n");
    return 1;
  }
  std::srand(123);
  mnist_data *train = nullptr, *samples = nullptr;
  unsigned int train_count = 0, test_count = 0;
  const std::string directory = argv[1];
  const int first = mnist_load((directory+"/train-images.idx3-ubyte").c_str(),
                              (directory+"/train-labels.idx1-ubyte").c_str(),&train,&train_count);
  const int second = mnist_load((directory+"/t10k-images.idx3-ubyte").c_str(),
                               (directory+"/t10k-labels.idx1-ubyte").c_str(),&samples,&test_count);
  if (first || second) { std::free(train); std::free(samples); return 1; }
  int status = 0;
  try {
    const auto start = std::chrono::steady_clock::now();
    learn(int(epochs),train,train_count);
    test(samples,test_count);
    const auto end_time = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(end_time-start).count();
    std::printf("Total time (learn + test) %lf secs \n",seconds);
  } catch (const std::exception& error) {
    std::fprintf(stderr,"Error: %s\n",error.what()); status = 1;
  }
  std::free(train); std::free(samples);
  return status;
}
