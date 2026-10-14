/**********************************************************************
  Copyright 2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

#include "hwt.h"
#include <cerrno>
#include <climits>

// Plain unsigned helper; include the missing16-bit propagation for all32bits.
static unsigned roundToPowerOf2(unsigned val) {
  if(!val)return 0;
  --val;for(unsigned shift=1;shift<32;shift<<=1)val|=val>>shift;
  return val+1;
}

// Source kernel lowering: full load/read/write barrier phases, no runtime shim.
static bool haarStage(const float *input,float *output,float *partial,
                      unsigned totalLevels,unsigned signalLength,unsigned levelsDone) {
  if(!input||!output||!partial||totalLevels<1||totalLevels>23||
     signalLength!=(1u<<totalLevels))return false;
  const unsigned levels=totalLevels>9?9:totalLevels;
  const unsigned localSize=(1u<<levels)/2;
  const unsigned teams=(signalLength/2)/localSize;
  for(unsigned groupId=0;groupId<teams;++groupId) {
    float lmem[512],data0[256],data1[256];
    for(unsigned localId=0;localId<localSize;++localId) {
      float t0=input[groupId*localSize*2+localId];
      float t1=input[groupId*localSize*2+localSize+localId];
      if(levelsDone==0){float r=1.f/sqrtf(float(signalLength));t0*=r;t1*=r;}
      lmem[localId]=t0;lmem[localSize+localId]=t1;
    }
    unsigned activeThreads=(1u<<levels)/2,midOutPos=signalLength/2;
    const float rsqrt_two=0.7071f; // Original approximate coefficient, NOT replaced.
    for(unsigned level=0;level<levels;++level) {
      for(unsigned localId=0;localId<activeThreads;++localId) {
        data0[localId]=lmem[2*localId];data1[localId]=lmem[2*localId+1];
      }
      // Every old value has been read before the first shared-memory write.
      for(unsigned localId=0;localId<activeThreads;++localId) {
        lmem[localId]=(data0[localId]+data1[localId])*rsqrt_two;
        unsigned globalPos=midOutPos+groupId*activeThreads+localId;
        output[globalPos]=(data0[localId]-data1[localId])*rsqrt_two;
      }
      midOutPos>>=1;activeThreads>>=1; // Complete source second barrier.
    }
    partial[groupId]=lmem[0];
  }
  return true;
}
static bool dumpArray(const char *prefix,const char *suffix,const float *data,size_t n) {
  char path[4096];int length=snprintf(path,sizeof(path),"%s.%s.bin",prefix,suffix);
  if(length<0||length>=int(sizeof(path)))return false;
  FILE*f=fopen(path,"wb");if(!f)return false;
  bool ok=fwrite(data,sizeof(float),n,f)==n;if(fclose(f))ok=false;return ok;
}

static bool runHaar(float*inData,float*dOutData,float*hOutData,float*dPartialOutData,unsigned signalLength) {
  if(!inData||!dOutData||!hOutData||!dPartialOutData)return false;

    unsigned int levels = 0;

    if(getLevels(signalLength,&levels))return false;

    unsigned int actualLevels = levels;

    //max levels on device should be decided by kernelWorkGroupSize
    //int tempVar = (int)(log((float)kernelInfo.kernelWorkGroupSize) / log((float)2));
    //int maxLevelsOnDevice = tempVar + 1;
    // Assume work group size is 256
    const int maxLevelsOnDevice = 9;

    float* temp = (float*)malloc(signalLength * sizeof(float));
    if(!temp)return false;
    memcpy(temp, inData, signalLength * sizeof(float));

    if(actualLevels==0){dOutData[0]=inData[0];hOutData[0]=inData[0];dPartialOutData[0]=inData[0];}
    int levelsDone = 0;
    int one = 1;
    unsigned int curLevels = 0;
    unsigned int curSignalLength;
    while((unsigned int)levelsDone < actualLevels)
    {
      curLevels = (levels < maxLevelsOnDevice) ? levels : maxLevelsOnDevice;

      // Set the signal length for current iteration
      if(levelsDone == 0)
      {
        curSignalLength = signalLength;
      }
      else
      {
        curSignalLength = (one << levels);
      }

      // Set group size
      // groupSize is derived inside haarStage from the same curLevels.

      unsigned int totalLevels = levels;


      // Complete source logical launch, retaining all levelsDone/staging copies.
      if(!haarStage(inData,dOutData,dPartialOutData,totalLevels,curSignalLength,levelsDone)){
        free(temp);return false;
      }


      if(levels <= maxLevelsOnDevice)
      {
        dOutData[0] = dPartialOutData[0];
        memcpy(hOutData, dOutData, (one << curLevels) * sizeof(float));
        memcpy(dOutData + (one << curLevels), hOutData + (one << curLevels),
            (signalLength  - (one << curLevels)) * sizeof(float));
        break;
      }
      else
      {
        levels -= maxLevelsOnDevice;
        memcpy(hOutData, dOutData, curSignalLength * sizeof(float));
        memcpy(inData, dPartialOutData, (one << levels) * sizeof(float));
        levelsDone += (int)maxLevelsOnDevice;
      }
    }

    memcpy(inData, temp, signalLength * sizeof(float));
    free(temp);
  
  return true;
}

int main(int argc, char * argv[])
{
  if (argc != 3) {
    std::cerr << "Usage: " << argv[0] << " <signal length> <repeat>\n";
    return 1;
  }
  long args[2];
  for(int j=0;j<2;++j){char*end=nullptr;errno=0;args[j]=strtol(argv[j+1],&end,10);
    if(errno||!argv[j+1][0]||*end||args[j]<=0||args[j]>INT_MAX){fprintf(stderr,"Invalid positive integer\n");return 1;}}
  if(args[0]>(1<<23)){fprintf(stderr,"signalLength > 2 ^ 23 not supported\n");return 1;}
  unsigned int signalLength=unsigned(args[0]);
  const int iterations=int(args[1]);

  // signal length must be power of 2
  signalLength = roundToPowerOf2(signalLength);

  unsigned int levels = 0;
  if (getLevels(signalLength, &levels) == 1) {
    std::cerr << "signalLength > 2 ^ 23 not supported\n";
    return 1;
  }

  // Allocate and init memory used by host
  float *inData = (float*)malloc(signalLength * sizeof(float));

  if(!inData){fprintf(stderr,"Allocation failed\n");return 1;}
  srand(2);
  for(unsigned int i = 0; i < signalLength; i++)
  {
    inData[i] = (float)(rand() % 10);
  }

  float *dOutData = (float*) malloc(signalLength * sizeof(float));

  if(!dOutData){free(inData);fprintf(stderr,"Allocation failed\n");return 1;}
  memset(dOutData, 0, signalLength * sizeof(float));

  float *dPartialOutData = (float*) malloc(signalLength * sizeof(float));

  if(!dPartialOutData){free(inData);free(dOutData);fprintf(stderr,"Allocation failed\n");return 1;}
  memset(dPartialOutData, 0, signalLength * sizeof(float));

  float *hOutData = (float*)malloc(signalLength * sizeof(float));

  if(!hOutData){free(inData);free(dOutData);free(dPartialOutData);fprintf(stderr,"Allocation failed\n");return 1;}
  memset(hOutData, 0, signalLength * sizeof(float));

  std::cout << "Executing kernel for " 
            << iterations << " iterations" << std::endl;
  std::cout << "-------------------------------------------" << std::endl;

{
  auto start = std::chrono::steady_clock::now();

  for(int i=0;i<iterations;++i) {
    if(!runHaar(inData,dOutData,hOutData,dPartialOutData,signalLength)){
      free(inData);free(dOutData);free(hOutData);free(dPartialOutData);
      fprintf(stderr,"Haar transform/allocation failed\n");return 1;
    }
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average device offload time " << (time * 1e-9f) / iterations << " (s)\n";
}

  const char *dump=getenv("HWT_SERIAL_DUMP");bool dump_ok=true;
  if(dump)dump_ok=dumpArray(dump,"input",inData,signalLength)&&dumpArray(dump,"out",dOutData,signalLength)&&
    dumpArray(dump,"partial",dPartialOutData,signalLength)&&dumpArray(dump,"host_stage",hOutData,signalLength);
  // Verify
  calApproxFinalOnHost(inData, hOutData, signalLength);

  if(dump)dump_ok=dumpArray(dump,"gold",hOutData,signalLength)&&dump_ok;
  bool ok = true;
  for(unsigned int i = 0; i < signalLength; ++i)
  {
    if(fabs(dOutData[i] - hOutData[i]) > 0.1f)
    {
      ok = false;
      break;
    }
  }

  free(inData);
  free(dOutData);
  free(dPartialOutData);
  free(hOutData);

  if(ok)
    std::cout << "PASS" << std::endl;
  else
    std::cout << "FAIL" << std::endl;

  if(!dump_ok){fprintf(stderr,"Output dump failed\n");return 1;}
  return 0;
}
