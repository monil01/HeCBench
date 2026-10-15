/**********************************************************************
  Copyright ©2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  • Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  • Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

#include <iostream>
#include <algorithm>
#include <vector>
#include <fstream>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <chrono>
#include <climits>
#include "StringSearch.h"
#include "search_kernels.h"
#include <cerrno>
#include <cstdint>
#include <new>
#include <cctype>
#ifndef SS_INPUT_DIR
#define SS_INPUT_DIR "data"
#endif

int verify(uint* resultCount, uint workGroupCount, 
    uint* result, uint searchLenPerWG, 
    std::vector<uint> &cpuResults,uint capacity) 
{
  if(!resultCount||!result||!searchLenPerWG||!workGroupCount||
     workGroupCount!=(uint64_t(capacity)+searchLenPerWG-1)/searchLenPerWG){
    std::cout<<"Failed\n"<<std::endl;return -1;}
  uint count=resultCount[0];
  if(count>std::min(searchLenPerWG,capacity)){std::cout<<"Failed\n"<<std::endl;return -1;}
  for(uint i=1; i<workGroupCount; ++i)
  {
    uint found=resultCount[i];
    if(found>std::min(searchLenPerWG,capacity-i*searchLenPerWG)||found>capacity-count){
      std::cout<<"Failed\n"<<std::endl;return -1;}
    if(found > 0)
    {
      memmove((result + count), (result + (i * searchLenPerWG)),
          found * sizeof(uint));
      count += found;
    }
  }
  std::sort(result, result+count);

  std::cout << "Device: found " << count << " times\n"; 

  // compare the results and see if they match
  bool pass = (count == cpuResults.size());
  pass = pass && std::equal (result, result+count, cpuResults.begin());
  if(pass)
  {
    std::cout << "Passed!\n" << std::endl;
    return 0;
  }
  else
  {
    std::cout << "Failed\n" << std::endl;
    return -1;
  }
}

static std::vector<uint> sourceCpuFind(const uchar*text,uint textLength,const std::string&subStr) {
  uint subStrLength=subStr.length();
  if(!subStrLength||subStrLength>textLength)return {};
  std::vector<uint> cpuResults;

  uint last = subStrLength - 1;
  uint badCharSkip[UCHAR_MAX + 1];

  // Initialize the table with default values
  uint scan = 0;
  for(scan = 0; scan <= UCHAR_MAX; ++scan)
  {
    badCharSkip[scan] = subStrLength;
  }

  // populate the table with analysis on pattern
  for(scan = 0; scan < last; ++scan)
  {
    badCharSkip[toupper(static_cast<uchar>(subStr[scan]))] = last - scan;
    badCharSkip[tolower(static_cast<uchar>(subStr[scan]))] = last - scan;
  }

  // search the text
  uint curPos = 0;
  while((textLength - curPos) > last)
  {
    int p=last;
    for(scan=(last+curPos); COMPARE(text[scan], static_cast<uchar>(subStr[p--])); scan -= 1)
    {
      if (scan == curPos)
      {
        cpuResults.push_back(curPos);
        break;
      }
    }
    curPos += (scan == curPos) ? 1 : badCharSkip[text[last+curPos]];
  }


  return cpuResults;
}
static bool dumpActual(const char*prefix,const uchar*text,uint textLength,const uchar*pattern,
    uint patternLength,uint iterations,const uint*counts,const uint*result,uint groups,uint maximum,uint mode) {
  uint found=0,positions=textLength-patternLength+1;
  for(uint g=0;g<groups;++g){uint span=std::min(maximum,positions-g*maximum);
    if(counts[g]>span||counts[g]>positions-found)return false;
    found+=counts[g];}
  char path[4096];int length=snprintf(path,sizeof(path),"%s.results.bin",prefix);
  if(length<0||length>=int(sizeof(path)))return false;
  FILE*f=fopen(path,"wb");if(!f)return false;
  uint header[8]={0x53535331u,textLength,patternLength,iterations,groups,maximum,found,mode};
  bool ok=fwrite(header,sizeof(uint),8,f)==8&&fwrite(pattern,1,patternLength,f)==patternLength&&
    fwrite(text,1,textLength,f)==textLength&&fwrite(counts,sizeof(uint),groups,f)==groups;
  for(uint g=0;g<groups&&ok;++g)ok=fwrite(result+g*maximum,sizeof(uint),counts[g],f)==counts[g];
  if(fclose(f))ok=false;
  return ok;
}
int main(int argc,char*argv[]) try
{
  if (argc != 4) {
    printf("Usage: %s <path to file> <substring> <repeat>\n", argv[0]);
    return 1;
  }
  std::string file = std::string(argv[1]); // "StringSearch_Input.txt";
  std::string subStr = std::string(argv[2]);
  char*endArg=nullptr;errno=0;long repeatArg=strtol(argv[3],&endArg,10);
  if(errno||!argv[3][0]||*endArg||repeatArg<1||repeatArg>INT_MAX){fprintf(stderr,"Invalid positive repeat\n");return 1;}
  int iterations=int(repeatArg);

  if(iterations < 1)
  {
    std::cout<<"Error, iterations cannot be 0 or negative. Exiting..\n";
    return 1;
  }

  // Check input text-file specified.
  if(file.length() == 0)
  {
    std::cout << "\n Error: Input File not specified..." << std::endl;
    return 1;
  }

  // Read the content of the file
  std::ifstream textFile(file.c_str(),
      std::ios::in|std::ios::binary|std::ios::ate);
  if(!textFile.is_open()&&file=="../ss-sycl/StringSearch_Input.txt"){
    textFile.clear();textFile.open(std::string(SS_INPUT_DIR)+"/StringSearch_Input.txt",
      std::ios::in|std::ios::binary|std::ios::ate);
  }
  if(! textFile.is_open())
  {
    std::cout << "\n Unable to open file: " << file << std::endl;
    return 1;
  }

  std::streamoff fileSize=textFile.tellg();
  if(fileSize<0||fileSize>INT_MAX||uint64_t(fileSize)>SIZE_MAX/sizeof(uint)){
    fprintf(stderr,"Unsupported text/index size\n");return 1;}
  uint textLength=uint(fileSize);
  std::vector<uchar>textStorage(size_t(textLength)+1,0);
  uchar*text=textStorage.data();
  textFile.seekg(0, std::ios::beg);
  if (!textFile.read ((char*)text, textLength))
  {
    std::cout << "\n Reading file failed " << std::endl;
    textFile.close();
    return 1;
  }
  textFile.close();

  uint subStrLength = subStr.length();
  if(subStrLength == 0)
  {
    std::cout << "\nError: Sub-String not specified..." << std::endl;
    return 1;
  }

  if (textLength < subStrLength)
  {
    std::cout << "\nText size less than search pattern (" << textLength
      << " < " << subStrLength << ")" << std::endl;
    return 1;
  }

#ifdef ENABLE_2ND_LEVEL_FILTER
  const bool secondFilter=true;
  if(subStrLength != 1 && (subStrLength <= 16 || subStrLength > 32))
  {
    std::cout << "\nSearch pattern size should be 1 or 17..32" << std::endl;
    return 1;
  }
#else
  const bool secondFilter=false;
  if(subStrLength>16){std::cerr<<"Search pattern size should be 1..16\n";return 1;}
#endif

  std::cout << "Search Pattern : " << subStr << std::endl;

  // Original independent CPU Boyer-Moore-Horspool source implementation.
  std::vector<uint>cpuResults=sourceCpuFind(text,textLength,subStr);

  std::cout << "CPU: found " << cpuResults.size() << " times\n"; 

  // Move subStr data host to device
  const uchar* pattern = (const uchar*) subStr.c_str();

  uint totalSearchPos = textLength - subStrLength + 1;
  uint searchLenPerWG = SEARCH_BYTES_PER_WORKITEM * LOCAL_SIZE;
  uint workGroupCount = (totalSearchPos + searchLenPerWG - 1) / searchLenPerWG;

  std::vector<uint>countStorage(workGroupCount,0),resultStorage(totalSearchPos,0);
  uint*resultCount=countStorage.data();uint*result=resultStorage.data();

  const uint patternLength = subStrLength;
  const uint maxSearchLength = searchLenPerWG;

  double time = 0.0;
  bool dump_ok=true;

{

/**
* @brief Naive kernel version of string search.
*        Find all pattern positions in the given text
* @param text               Input Text
* @param textLength         Length of the text
* @param pattern            Pattern string
* @param patternLength      Pattern length
* @param result       Result of all matched positions
* @param resultCount   Result counts per Work-Group
* @param maxSearchLength    Maximum search positions for each work-group
* @param localPattern       local buffer for the search pattern
*/
  if(subStrLength == 1)
  {
    std::cout <<
      "\nRun only Naive-Kernel version of String Search for pattern size = 1" <<
      std::endl;
    std::cout << "\nExecuting String search naive for " <<
      iterations << " iterations" << std::endl;

    auto start = std::chrono::steady_clock::now();

    for(int i=0;i<iterations;++i) {
      if(!searchNaive(text,textLength,pattern,patternLength,result,resultCount,workGroupCount,maxSearchLength)){fprintf(stderr,"Invalid search kernel domain/queue state\n");return 1;}
    }
    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    // Read Results Count per workGroup

    if(const char*prefix=getenv("SS_SERIAL_DUMP"))
      dump_ok=dumpActual(prefix,text,textLength,pattern,patternLength,iterations,resultCount,result,workGroupCount,maxSearchLength,patternLength==1?1:3);
    verify(resultCount,workGroupCount,result,searchLenPerWG,cpuResults,totalSearchPos); 
  }

  /*
 @param text               Input Text
 @param textLength         Length of the text
 @param pattern            Pattern string
 @param patternLength      Pattern length
 @param result       Result of all matched positions
 @param resultCount   Result counts per Work-Group
 @param maxSearchLength    Maximum search positions for each work-group
 @param localPattern       local buffer for the search pattern
 @param stack1             local stack for store initial 2-byte match 
 @param stack2             local stack for store initial 10-byte match positions
 */
  if(subStrLength > 1) {
    std::cout << "\nExecuting String search with load balance for " <<
      iterations << " iterations" << std::endl;

    auto start = std::chrono::steady_clock::now();

    for(int i=0;i<iterations;++i) {
      if(!searchLoadBalance(text,textLength,pattern,patternLength,result,resultCount,workGroupCount,maxSearchLength,secondFilter)){fprintf(stderr,"Invalid search kernel domain/queue state\n");return 1;}
    }

    auto end = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    // Read Results Count per workGroup

    if(const char*prefix=getenv("SS_SERIAL_DUMP"))
      dump_ok=dumpActual(prefix,text,textLength,pattern,patternLength,iterations,resultCount,result,workGroupCount,maxSearchLength,patternLength==1?1:3);
    verify(resultCount,workGroupCount,result,searchLenPerWG,cpuResults,totalSearchPos); 
  }

  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / iterations);
}

  if(!dump_ok){fprintf(stderr,"Output dump failed\n");return 1;}
  return 0; // Original verify failure still reports Failed and returns0.
}catch(const std::bad_alloc&){fprintf(stderr,"Allocation failed\n");return 1;}
