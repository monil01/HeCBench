#include <cerrno>
#include <climits>
#include <cstring>
#include <cstdint>
#include "state_io.h"
// Copyright (c) 2019-2020, NVIDIA CORPORATION.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include "reference.h"

///////////////////////////////////////////////////////////////////////////////
//                                SOSFILT                                    //
///////////////////////////////////////////////////////////////////////////////
#define MAX_THREADS 256
#define THREADS 64

template<typename T, int shared_mem_size>
void sosfilt(const int n_signals,const int n_samples,const int n_sections,
    const int zi_width,const T *__restrict__ sos,const T *__restrict__ zi,
    T *__restrict__ x_in) {
  if(n_sections!=THREADS || zi_width!=2 || n_samples<n_sections || n_signals<1) {
    fprintf(stderr,"Unsupported source SOS geometry\n");exit(1);
  }
  for(int ty=0;ty<n_signals;++ty) {
    T smem[shared_mem_size];
    T *s_out=smem,*s_zi=s_out+n_sections,*s_sos=s_zi+n_sections*zi_width;
    T pending[THREADS];
    for(int tx=0;tx<THREADS;++tx) {
      s_out[tx]=0;
      for(int i=0;i<zi_width;++i)s_zi[tx*zi_width+i]=zi[ty*n_sections*zi_width+tx*zi_width+i];
      for(int i=0;i<sos_width;++i)s_sos[tx*sos_width+i]=sos[tx*sos_width+i];
    } // original initialization publication
    const int load_size=n_sections-1,unload_size=n_samples-load_size;
    for(int n=0;n<load_size;++n) {
      for(int tx=0;tx<THREADS;++tx) {
        T x_n=(tx==0)?x_in[ty*n_samples+n]:s_out[tx-1];
        T temp=s_sos[tx*sos_width+0]*x_n+s_zi[tx*zi_width+0];
        s_zi[tx*zi_width+0]=s_sos[tx*sos_width+1]*x_n-s_sos[tx*sos_width+4]*temp+s_zi[tx*zi_width+1];
        s_zi[tx*zi_width+1]=s_sos[tx*sos_width+2]*x_n-s_sos[tx*sos_width+5]*temp;
        pending[tx]=temp;
      } // all reads/updates complete before any shared output changes
      for(int tx=0;tx<THREADS;++tx)s_out[tx]=pending[tx];
    }
    for(int n=load_size;n<n_samples;++n) {
      for(int tx=0;tx<THREADS;++tx) {
        T x_n=(tx==0)?x_in[ty*n_samples+n]:s_out[tx-1];
        T temp=s_sos[tx*sos_width+0]*x_n+s_zi[tx*zi_width+0];
        s_zi[tx*zi_width+0]=s_sos[tx*sos_width+1]*x_n-s_sos[tx*sos_width+4]*temp+s_zi[tx*zi_width+1];
        s_zi[tx*zi_width+1]=s_sos[tx*sos_width+2]*x_n-s_sos[tx*sos_width+5]*temp;
        pending[tx]=temp;
      }
      for(int tx=0;tx<THREADS;++tx)
        if(tx<load_size)s_out[tx]=pending[tx];
        else x_in[ty*n_samples+n-load_size]=pending[tx];
    }
    for(int n=0;n<n_sections;++n) {
      for(int tx=0;tx<THREADS;++tx) if(tx>n) {
        T x_n=s_out[tx-1];
        T temp=s_sos[tx*sos_width+0]*x_n+s_zi[tx*zi_width+0];
        s_zi[tx*zi_width+0]=s_sos[tx*sos_width+1]*x_n-s_sos[tx*sos_width+4]*temp+s_zi[tx*zi_width+1];
        s_zi[tx*zi_width+1]=s_sos[tx*sos_width+2]*x_n-s_sos[tx*sos_width+5]*temp;
        pending[tx]=temp;
      }
      for(int tx=0;tx<THREADS;++tx) if(tx>n) {
        if(tx<load_size)s_out[tx]=pending[tx];
        else x_in[ty*n_samples+n+unload_size]=pending[tx];
      }
    }
  }
}

template <typename T>
bool filtering (const int repeat, const int n_signals, const int n_samples,
                const int n_sections, const int zi_width)
{
  // the number of second-order sections must be less than max threads per block
  assert(MAX_THREADS >= n_sections);

  // The number of samples must be greater than or equal to the number of sections
  assert(n_samples >= n_sections);

  // randomize input data
  srand(2);

  const int blocks = n_signals;

  // Second-order section digital filter
  const int sos_size = n_sections * sos_width ;

  T* sos = (T*) malloc (sizeof(T) * sos_size);
  if(!sos) {fprintf(stderr,"Allocation failed\n");return false;}
  for (int i = 0; i < n_sections; i++)
    for (int j = 0; j < sos_width; j++)
      sos[i*sos_width+j] = (T)1 ; // for test

  // initial  conditions
  const int z_size = n_sections * blocks * zi_width;
  T* zi = (T*) malloc (sizeof(T) * z_size);
  if(!zi) {free(sos);fprintf(stderr,"Allocation failed\n");return false;}
  for (int i = 0; i < z_size; i++) zi[i] = (T)1; // for test

  // input signals
  const int x_size = n_signals * n_samples;
  T* x_in = (T*) malloc (sizeof(T) * x_size);
  T* x_ref = (T*) malloc (sizeof(T) * x_size);
  if(!x_in || !x_ref) {free(sos);free(zi);free(x_in);free(x_ref);fprintf(stderr,"Allocation failed\n");return false;}
  for (int i = 0; i < n_signals; i++)
    for (int j = 0; j < n_samples; j++)
      x_ref[i*n_samples+j] = x_in[i*n_samples+j] = (T)std::sin(2*3.14*(i+1+j));


  bool evidence_ok=sos_save_state(sizeof(T),0,repeat,n_signals,n_samples,n_sections,zi_width,sos,zi,x_in,x_ref);
  bool native_ok=true;
  //const int shared_mem_size = (out_size + z_size + sos_size);
#ifdef DEBUG
  const int shared_mem_size = THREADS + THREADS*2*2 + THREADS*sos_width;
#else
  const int shared_mem_size = THREADS + THREADS*8*2 + THREADS*sos_width;
#endif

  {
    // warmup and validate
    for (int n = 0; n < 30; n++) {
      sosfilt<T, shared_mem_size>(
        n_signals,
        n_samples,
        n_sections,
        zi_width,
        sos,
        zi,
        x_in);

      reference<T>(
        n_signals,
        n_samples,
        n_sections,
        zi_width,
        sos,
        zi,
        x_ref);
    }

    bool ok = compare_results<T>(x_ref, x_in, n_signals * n_samples, 1e-4, 1e-4);

    native_ok=ok;
    printf("%s\n",ok?"PASS":"FAIL");
    evidence_ok=sos_save_state(sizeof(T),30,repeat,n_signals,n_samples,n_sections,zi_width,sos,zi,x_in,x_ref) && evidence_ok;

    auto start = std::chrono::steady_clock::now();

    for (int n = 0; n < repeat; n++) {
      sosfilt<T, shared_mem_size>(
        n_signals,
        n_samples,
        n_sections,
        zi_width,
        sos,
        zi,
        x_in);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %lf (s)\n", time * 1e-9 / repeat);
    for(int i=0;i<x_size;++i) if(!std::isfinite(x_in[i]))native_ok=false;
    evidence_ok=sos_save_state(sizeof(T),30u+(unsigned)repeat,repeat,n_signals,n_samples,n_sections,zi_width,sos,zi,x_in,x_ref) && evidence_ok;
  }

  free(x_in);
  free(x_ref);
  free(sos);
  free(zi);
  return native_ok && evidence_ok;
}

#ifndef SOSFIL_NO_MAIN
int main(int argc, char** argv)
{
  if (argc != 2)
  {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  if(!*argv[1])return 1;
  for(const char *p=argv[1];*p;++p)if(*p<'0'||*p>'9')return 1;
  errno=0;char *end;long parsed=strtol(argv[1],&end,10);
  if(errno || *end || parsed<1 || parsed>INT_MAX)return 1;
  const int repeat=(int)parsed;
  const int numSections = THREADS;

#ifdef DEBUG
  const int numSignals = 2;
  const int numSamples = THREADS+1;
#else
  // shared memory size depends on numSignals, so it may cause kernel launch failure
  const int numSignals = 8;
  const int numSamples = 1000000;
#endif

  const int zi_width = 2;

  printf("Single-precision second-order-section filtering of digital signals\n");
  bool fp32=filtering<float>(repeat,numSignals,numSamples,numSections,zi_width);

  printf("Double-precision second-order-section filtering of digital signals\n");
  bool fp64=filtering<double>(repeat,numSignals,numSamples,numSections,zi_width);
  return fp32 && fp64 ? 0 : 1;
}
#endif
