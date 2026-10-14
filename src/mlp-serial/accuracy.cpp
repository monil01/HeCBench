#define main benchmark_main
#include "main.cpp"
#undef main

int main() {
  const std::vector<float> input={1.f,-2.f};
  const std::vector<std::vector<float>> weights={{3.f,4.f,5.f,6.f},{2.f,-1.f,1.f,3.f}};
  const std::vector<std::vector<float>> biases={{.5f,-.5f},{1.f,.25f}};
  const std::vector<int> features={2,2};
  const float known[2][2][2]={{{-3.f,-26.f},{-0.5f,-26.75f}},{{0.f,0.f},{1.f,.25f}}};
  for (int relu=0;relu<2;++relu)
    for (int bias=0;bias<2;++bias) {
      std::vector<float> actual;
      forward(input,weights,biases,features,1,2,relu,bias,actual);
      const auto expected=mathematical_forward(input,weights,biases,features,1,2,relu,bias);
      for (int i=0;i<2;++i)
        if (actual[i]!=known[relu][bias][i] || expected[i]!=known[relu][bias][i]) {
          fprintf(stderr,"FAIL known matrix contraction relu%d bias%d coordinate%d\n",relu,bias,i); return 1;
        }
      if (!verify(actual,expected)) return 1;
      actual.back()=NAN;
      if (verify(actual,expected)) return 1;
    }
  puts("PASS exact hand-derived multilayer/bias/ReLU answers and NaN rejection");
  return 0;
}
