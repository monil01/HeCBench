#include "common.h"
#include "lud.h"
#include <getopt.h>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <climits>
#include <chrono>
#include <stdexcept>
#include <string>
#include <cmath>

static int dimension(const char *text) {
  char *end=nullptr; errno=0; long n=std::strtol(text,&end,10);
  if(errno || end==text || *end || n<16 || n>INT_MAX || n%16)
    throw std::runtime_error("Matrix dimension must be a positive multiple of16");
  return static_cast<int>(n);
}
int main(int argc,char **argv) {
  float *matrix=nullptr,*original=nullptr;
  try {
    int n=32; bool verify=false;
    const char *input=nullptr;
    option options[]={{"input",1,nullptr,'i'},{"size",1,nullptr,'s'},
                      {"verify",0,nullptr,'v'},{nullptr,0,nullptr,0}};
    int opt; bool any=false;
    while((opt=getopt_long(argc,argv,":vs:i:",options,nullptr))!=-1) {
      any=true;
      if(opt=='s') { n=dimension(optarg); std::printf("Generate input matrix internally, size =%d\n",n); }
      else if(opt=='i') input=optarg;
      else if(opt=='v') verify=true;
      else throw std::runtime_error("invalid option or missing argument");
    }
    if(!any || optind<argc) throw std::runtime_error("Usage: main [-v] [-s matrix_size|-i input_file]");
    if(input) {
      std::printf("Reading matrix from file %s\n",input);
      if(create_matrix_from_file(&matrix,input,&n)!=RET_SUCCESS) throw std::runtime_error("Invalid matrix file");
    } else {
      std::printf("Creating matrix internally size=%d\n",n);
      if(create_matrix(&matrix,n)!=RET_SUCCESS) throw std::runtime_error("Matrix allocation failed");
    }
    if(verify) { std::printf("Before LUD\n"); matrix_duplicate(matrix,&original,n);
      if(!original) throw std::runtime_error("Reference allocation failed"); }
    if(const char *path=std::getenv("LUD_INPUT_DUMP")) write_lud_matrix(path,matrix,n);
    std::printf("WG size of kernel = 16 X 16\n"); std::fflush(stdout);
    auto start=std::chrono::steady_clock::now();
    lud_serial(matrix,n);
    auto stop=std::chrono::steady_clock::now();
    double seconds=std::chrono::duration<double>(stop-start).count();
    std::printf("Total kernel execution time : %lf (s)\n",seconds);
    std::printf("Serial execution time (s): %lf\n",seconds);
    std::fflush(stdout);
    for(size_t i=0;i<(size_t)n*n;++i)
      if(!std::isfinite(matrix[i])) throw std::runtime_error("Nonfinite LU output");
    if(const char *path=std::getenv("LUD_OUTPUT_DUMP")) write_lud_matrix(path,matrix,n);
    bool ok=true;
    if(verify) {
      std::printf("After LUD\n>>>Verify<<<<\n");
      ok=lud_reconstruct(original,matrix,n,true);
    }
    std::free(original); std::free(matrix); return ok?0:1;
  } catch(const std::exception &e) {
    std::free(original); std::free(matrix);
    std::fprintf(stderr,"Error: %s\n",e.what()); return 1;
  }
}
