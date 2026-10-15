/***********************************************************
 * Developed for Seminar in Parallelisation of Physics
 * Calculations on GPUs with CUDA, Department of Physics
 * Technical University of Munich.
 * Author: Binu Amaratunga
 ***********************************************************/
// Plain CPU driver preserving FP64 storage, physical work and timing boundaries.
#include "fft.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <cstring>
#include <exception>

static bool positive_int(const char* text,int& value) {
  char* end=nullptr;errno=0;long parsed=std::strtol(text,&end,10);
  if(errno||end==text||*end||parsed<=0||parsed>INT_MAX) return false;
  value=(int)parsed;return true;
}

int main(int argc,char** argv) {
  int n=0,repeat=0;
  if(argc!=3) {
    std::printf("Usage: %s <the transform size in the x and y dimensions> <repeat>\n",argv[0]);return 1;
  }
  if(!positive_int(argv[1],n)||!positive_int(argv[2],repeat)||(n&(n-1))||n>32768) {
    std::fprintf(stderr,"Transform size must be a positive power of two with N*N in int range; repeat must be positive.\n");return 1;
  }
  try {
    const size_t count=(size_t)n*n;
    std::printf("Running FFT for %d x %d = %d = 2 ^ %d data points...\n",n,n,(int)count,(int)(std::log((double)count)/std::log(2.0)));
    std::vector<std::complex<double>> input_data(count),fft_data(count);
    std::vector<double> output_data(count),input_data_ref(count),output_data_ref(count);
    make_double_slit(input_data,input_data_ref,n);
    // Source device allocation/plan setup and column scratch are outside timing.
    std::vector<std::complex<double>> device_data(count),column(n);
    double elapsed_ns=0.0;
    for(int iter=0;iter<repeat;++iter) {
      std::memcpy(device_data.data(),input_data.data(),count*sizeof(device_data[0]));
      const auto start=std::chrono::steady_clock::now();
      fft2d(device_data,column,n);
      const auto end=std::chrono::steady_clock::now();
      elapsed_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    }
    // Final output copy once after all actual transforms.
    std::memcpy(fft_data.data(),device_data.data(),count*sizeof(fft_data[0]));
    std::printf("Average execution time of FFT: %lf ms\n",elapsed_ns*1e-6/repeat);
    for(size_t i=0;i<count;++i) output_data[i]=fft_data[i].real()*fft_data[i].real()+fft_data[i].imag()*fft_data[i].imag();
    slit_observe("input_complex",input_data.data(),count*sizeof(input_data[0]));
    slit_observe("device_complex",device_data.data(),count*sizeof(device_data[0]));
    slit_observe("fft_complex",fft_data.data(),count*sizeof(fft_data[0]));
    slit_observe("power",output_data.data(),count*sizeof(double));
    slit_observe("reference_input",input_data_ref.data(),count*sizeof(double));
    source_reference(input_data_ref.data(),output_data_ref.data(),n);
    slit_observe("reference_power",output_data_ref.data(),count*sizeof(double));
    const bool ok=check_output(output_data.data(),output_data_ref.data(),count);
    std::printf("%s\n",ok?"PASS":"FAIL");
    return ok?0:2;
  } catch(const std::exception& e) {
    std::fprintf(stderr,"slit: %s\n",e.what());return 2;
  }
}
