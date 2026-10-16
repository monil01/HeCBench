/**********************************************************************
  Copyright ©2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  •   Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  •   Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

#include "scan.h"
#include "capture.h"
#include <chrono>
#include <cerrno>
#include <climits>
#include <stdexcept>

static unsigned number(const char *s) {
  char *end=nullptr; errno=0;
  unsigned long n=std::strtoul(s,&end,10);
  if(errno || s[0]=='-' || end==s || *end || !n || n>INT_MAX)
    throw std::runtime_error("Invalid positive integer");
  return static_cast<unsigned>(n);
}
int main(int argc,char **argv) {
  if(argc!=4) {
    std::cout<<"Usage: "<<argv[0]<<" <repeat> <input length> <block size>\n";
    return 1;
  }
  try {
    unsigned repeats=number(argv[1]),length=number(argv[2]),block=number(argv[3]);
    if(length>(1u<<30) || length<4 || block<2 || (block & (block-1)))
      throw std::runtime_error("Length must be 4..2^30; block must be a power of two >=2");
    unsigned rounded=1;
    while(rounded<length) rounded*=2;
    length=rounded; block=std::min(block,length/2);
    ScanBuffers buffers(length,block);
    std::vector<float> input(length),reference(length);
    fillRandom<float>(input.data(),length,1,0,255);
    std::cout<<"Executing kernel for "<<repeats<<" iterations\n"
             <<"-------------------------------------------\n";
    auto start=std::chrono::steady_clock::now();
    for(unsigned n=0;n<repeats;++n) buffers.run(input.data());
    auto stop=std::chrono::steady_clock::now();
    std::cout<<"Average execution time of scan kernels: "
             <<std::chrono::duration<double,std::micro>(stop-start).count()/repeats<<" (us)\n";
    for(unsigned i=1;i<length;++i) reference[i]=input[i-1]+reference[i-1];
    bool ok=compare<float>(buffers.output[0].data(),reference.data(),length,.001f);
    scan_capture(input.data(),reference.data(),length,repeats,buffers);
    std::cout<<(ok?"PASS":"FAIL")<<std::endl;
    return ok?0:1;
  } catch(const std::exception &e) {
    std::cerr<<"Error: "<<e.what()<<'\n'; return 1;
  }
}
