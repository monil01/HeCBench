/*
   Copyright (c) 2015-2016 Advanced Micro Devices, Inc. All rights reserved.

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in
   all copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
   THE SOFTWARE.
   */
// Modified 2026-10-15: full-work serial OMP-derived reference.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <climits>
#include <cerrno>
#include <vector>
#include "kernels.h"
#include "evidence.h"
static_assert(sizeof(unsigned)==4 && sizeof(int)==4,"source integer representation");
#define MAXDISTANCE (200)

static unsigned positive(const char *text) {
  char *end=nullptr;errno=0;unsigned long long value=std::strtoull(text,&end,10);
  if(errno||!*text||*text=='-'||*end||!value||value>UINT_MAX)return 0;
  return unsigned(value);
}
int main(int argc,char **argv) {
  if(argc!=4) {std::printf("Usage: %s <number of nodes> <iterations> <block size>\n",argv[0]);return 1;}
  unsigned requested=positive(argv[1]),numNodes=requested,numIterations=positive(argv[2]),blockSize=positive(argv[3]);
  if(!numNodes||!numIterations||!blockSize)return 1;
  uint64_t rounded=(uint64_t(numNodes)+blockSize-1)/blockSize*blockSize;
  // Source uint matrixSizeBytes and signed initialization index domain.
  if(rounded>UINT_MAX||rounded*rounded>UINT_MAX/sizeof(unsigned))return 1;
  numNodes=unsigned(rounded);
  size_t matrixSize=size_t(numNodes)*numNodes,matrixSizeBytes=matrixSize*sizeof(unsigned);
  std::vector<unsigned> hostD(matrixSize),hostP(matrixSize),pathDistanceMatrix(matrixSize),pathMatrix(matrixSize),
                        verificationPathDistanceMatrix(matrixSize),verificationPathMatrix(matrixSize);
  std::vector<unsigned> raw(std::getenv("FW_CAPTURE")?matrixSize:0);
  std::srand(2);
  for(unsigned i=0;i<numNodes;++i)for(unsigned j=0;j<numNodes;++j) {
    int index=i*numNodes+j;unsigned draw=std::rand();
    if(!raw.empty())raw[index]=draw;
    hostD[index]=draw%(MAXDISTANCE+1);
  }
  for(unsigned i=0;i<numNodes;++i)hostD[i*numNodes+i]=0;
  for(unsigned i=0;i<numNodes;++i) {
    for(unsigned j=0;j<i;++j) {hostP[i*numNodes+j]=i;hostP[j*numNodes+i]=j;}
    hostP[i*numNodes+i]=i;
  }
  std::memcpy(verificationPathDistanceMatrix.data(),hostD.data(),matrixSizeBytes);
  std::memcpy(verificationPathMatrix.data(),hostP.data(),matrixSizeBytes);
  // P1: source host P is initialized but accelerator mapalloc is not copied.
  // Retain existing defined serial row-index initial state, no undefined parity.
  std::memcpy(pathMatrix.data(),hostP.data(),matrixSizeBytes);
  Evidence evidence(requested,numNodes,numIterations,blockSize,raw.data(),hostD.data(),hostP.data());
  float total_time=0.f;
  for(unsigned iteration=0;iteration<numIterations;++iteration) {
    // Source host matrix remains original until final device-to-host update.
    std::memcpy(pathDistanceMatrix.data(),hostD.data(),matrixSizeBytes);
    evidence.before(pathDistanceMatrix.data(),pathMatrix.data());
    auto start=std::chrono::steady_clock::now();
    floydWarshall(pathDistanceMatrix.data(),pathMatrix.data(),numNodes);
    auto end=std::chrono::steady_clock::now();
    auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
    total_time+=time;
    evidence.after(pathDistanceMatrix.data(),pathMatrix.data());
  }
  std::printf("Average kernel execution time %f (s)\n",(total_time*1e-9f)/numIterations);
  floydWarshallCPUReference(verificationPathDistanceMatrix.data(),verificationPathMatrix.data(),numNodes);
  int native=std::memcmp(pathDistanceMatrix.data(),verificationPathDistanceMatrix.data(),matrixSizeBytes)==0;
  std::printf("%s\n",native?"PASS":"FAIL");
  if(!native&&numNodes<=8) {
    for(unsigned i=0;i<numNodes;++i) {
      for(unsigned j=0;j<numNodes;++j)std::printf("host: %u ",verificationPathDistanceMatrix[i*numNodes+j]);
      std::printf("\n");
    }
    for(unsigned i=0;i<numNodes;++i) {
      for(unsigned j=0;j<numNodes;++j)std::printf("device: %u ",pathDistanceMatrix[i*numNodes+j]);
      std::printf("\n");
    }
  }
  evidence.finish(verificationPathDistanceMatrix.data(),verificationPathMatrix.data(),native);
  return 0; // Original returns0 even after FAIL; runner separately enforces PASS.
}
