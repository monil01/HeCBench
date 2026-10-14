// Authentic Daphne points2image serial driver. Florian Stock, TU Darmstadt,
// Apache-2.0; protocol from pre-synthetic HeCBench common/main.cpp.
#include "points2image.hpp"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>

static void usage(const char* name) {
  std::cout<<"Usage: \n"<<name<<" [-p N]\nOptions:\n  -p N   executes N invocations in sequence,"
           <<"before taking time and check the result.\n         Default: N=1\n";
}
int main(int argc,char** argv) {
  int pipeline=1;
  if(argc!=1 && argc!=3) { usage(argv[0]);return 2; }
  if(argc==3) {
    if(strcmp(argv[1],"-p")) { usage(argv[0]);return 3; }
    char* end=nullptr;errno=0;
    const long v=strtol(argv[2],&end,10);
    if(errno || end==argv[2] || *end || v<1 || v>INT_MAX) { usage(argv[0]);return 4; }
    pipeline=static_cast<int>(v);
    std::cout<<"Invoking kernel "<<pipeline<<" time(s) per measure/checking step\n";
  }
  const char* configured=getenv("DAPHNE_DATA_DIR");
  const std::string dir=configured ? configured:"data";
  std::cout<<"Open testcase and reference data streams\n";
  std::ifstream input(dir+"/p2i_input.dat",std::ios::binary);
  if(!input) { std::cerr<<"Error opening the input data file\n";return 254; }
  std::ifstream reference(dir+"/p2i_output.dat",std::ios::binary);
  if(!reference) { std::cerr<<"Error opening the output data file\n";return 254; }
  try {
    const int cases=read_case_count(input);
    std::cout<<"the total number of testcases = "<<cases<<"\nDone\n"<<std::endl;
    double seconds=0,max_delta=0;
    bool correct=true;
    for(int processed=0;processed<cases;) {
      const int count=std::min(pipeline,cases-processed);
      std::vector<Frame> frames;
      frames.reserve(count);
      for(int i=0;i<count;++i) frames.push_back(read_frame(input));
      std::vector<Image> results(count);
      const auto start=std::chrono::steady_clock::now();
      for(int i=0;i<count;++i) results[i]=pointcloud2_to_image(frames[i]);
      const auto end=std::chrono::steady_clock::now();
      seconds+=std::chrono::duration<double>(end-start).count();
      for(int i=0;i<count;++i) {
        const Image golden=read_image(reference);
        correct=compare_image(results[i],golden,max_delta) && correct;
      }
      processed+=count;
    }
    if(input.peek()!=std::char_traits<char>::eof() || reference.peek()!=std::char_traits<char>::eof())
      throw std::runtime_error("Unexpected trailing testcase or reference data.");
    std::cout<<"Elapsed time: "<<seconds<<" seconds, average time per testcase (#"
             <<cases<<"): "<<seconds/cases<<" seconds"<<std::endl;
    std::cout<<"checking output \nmax delta: "<<max_delta<<"\n"<<(correct ? "PASS":"FAIL")<<"\n";
    return correct ? 0:1;
  } catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';return 253;
  }
}
