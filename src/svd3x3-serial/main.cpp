#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <cstdlib>
#include <chrono>
#include <climits>
#include <cerrno>
#include <cstring>
#include <cstdio>
#include <string>

#include "kernels.cpp"

void runDevice(float* input, float* output, int testsize, int repeat)
{
  {
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      for (int tid = 0; tid < testsize; tid++) {
        svd(input[tid + 0 * testsize], input[tid + 1 * testsize], input[tid + 2 * testsize],
            input[tid + 3 * testsize], input[tid + 4 * testsize], input[tid + 5 * testsize],
            input[tid + 6 * testsize], input[tid + 7 * testsize], input[tid + 8 * testsize],
  
            output[tid + 0 * testsize], output[tid + 1 * testsize], output[tid + 2 * testsize],
            output[tid + 3 * testsize], output[tid + 4 * testsize], output[tid + 5 * testsize],
            output[tid + 6 * testsize], output[tid + 7 * testsize], output[tid + 8 * testsize],
            output[tid + 9 * testsize], output[tid + 10 * testsize], output[tid + 11 * testsize],
            output[tid + 12 * testsize], output[tid + 13 * testsize], output[tid + 14 * testsize],
            output[tid + 15 * testsize], output[tid + 16 * testsize], output[tid + 17 * testsize],
            output[tid + 18 * testsize], output[tid + 19 * testsize], output[tid + 20 * testsize]);
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);
  }
}

void svd3x3_ref(float* input, float* output, int testsize)
{
  for (int tid = 0; tid < testsize; tid++) 
    svd(
      input[tid + 0 * testsize], input[tid + 1 * testsize], input[tid + 2 * testsize],
      input[tid + 3 * testsize], input[tid + 4 * testsize], input[tid + 5 * testsize],
      input[tid + 6 * testsize], input[tid + 7 * testsize], input[tid + 8 * testsize],

      output[tid + 0 * testsize], output[tid + 1 * testsize], output[tid + 2 * testsize],
      output[tid + 3 * testsize], output[tid + 4 * testsize], output[tid + 5 * testsize],
      output[tid + 6 * testsize], output[tid + 7 * testsize], output[tid + 8 * testsize],
      output[tid + 9 * testsize], output[tid + 10 * testsize], output[tid + 11 * testsize],
      output[tid + 12 * testsize], output[tid + 13 * testsize], output[tid + 14 * testsize],
      output[tid + 15 * testsize], output[tid + 16 * testsize], output[tid + 17 * testsize],
      output[tid + 18 * testsize], output[tid + 19 * testsize], output[tid + 20 * testsize]
    );
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    std::cout << "Usage: " << argv[0] << " <path to file> <repeat>\n";
    return 1;
  }

  // Load data
  const char* filename = argv[1];
  char *end=nullptr;errno=0;long parsed=std::strtol(argv[2],&end,10);
  if(errno||!end||*end||parsed<=0||parsed>INT_MAX){std::cerr<<"Invalid repeat count\n";return 1;}
  const int repeat=int(parsed);

  std::ifstream myfile (filename);
  // Only the exact absent original standard path uses authenticated owned data.
  if(!myfile.is_open() && std::strcmp(filename,"../svd3x3-cuda/Dataset_1M.txt")==0) {
    myfile.clear();myfile.open("data/Dataset_1M.txt");
  }
  if (!myfile.is_open()) {
    std::cout << "ERROR: failed to open " << filename << std::endl;
    return -1;
  }

  int testsSize=0;
  if(!(myfile>>testsSize)||testsSize<=0||testsSize>INT_MAX/21) {
    std::cerr<<"ERROR: invalid dataset size\n";return 1;
  }
  std::cout << "dataset size: " << testsSize << std::endl;
  if (testsSize <= 0) {
    std::cout << "ERROR: invalid dataset size\n";
    return -1;
  }

  float* input = (float*)malloc(sizeof(float) * 9 * testsSize);

  // host and device results
  float* result = (float*)malloc(sizeof(float) * 21 * testsSize);
  float* result_h = (float*)malloc(sizeof(float) * 21 * testsSize);

  if(!input||!result||!result_h){free(input);free(result);free(result_h);std::cerr<<"Allocation failed\n";return 1;}
  int count = 0;
  for (int i = 0; i < testsSize; i++)
    for (int j = 0; j < 9; j++) {
      if(!(myfile>>input[count])||!std::isfinite(input[count])) {
        free(input);free(result);free(result_h);std::cerr<<"ERROR: truncated/nonfinite input\n";return 1;
      }
      ++count;
    }
  std::string extra;
  if(myfile>>extra){free(input);free(result);free(result_h);std::cerr<<"ERROR: extra input\n";return 1;}
  myfile.close();

  // Source SVD 3x3 algorithm on the scalar host 
  runDevice(input, result, testsSize, repeat);

  bool ok = true;
  svd3x3_ref(input, result_h, testsSize);

  // Source comparison tolerance, strengthened to observe every output field.
  for (size_t i = 0; i < size_t(21)*testsSize; i++)
  {
    if (!std::isfinite(result[i]) || !std::isfinite(result_h[i]) || fabsf(result[i] - result_h[i]) > 1e-3) {
      std::cout << result[i] << " " << result_h[i] << std::endl;
      ok = false;
      break;
    }
  }

  if (ok)
    std::cout << "PASS\n";
  else
    std::cout << "FAIL\n";

  if(const char *prefix=std::getenv("SVD3X3_SERIAL_DUMP")) {
    std::string inpath=std::string(prefix)+".input.f32",outpath=std::string(prefix)+".output.f32";
    FILE *fi=std::fopen(inpath.c_str(),"wb"),*fo=std::fopen(outpath.c_str(),"wb");
    bool good=fi&&fo;
    if(fi){if(std::fwrite(input,sizeof(float),size_t(9)*testsSize,fi)!=size_t(9)*testsSize)good=false;if(std::fclose(fi))good=false;}
    if(fo){if(std::fwrite(result,sizeof(float),size_t(21)*testsSize,fo)!=size_t(21)*testsSize)good=false;if(std::fclose(fo))good=false;}
    if(!good){std::cerr<<"SVD dump failed\n";free(input);free(result);free(result_h);return 1;}
  }
  free(input);
  free(result);
  free(result_h);
  return 0;
}
