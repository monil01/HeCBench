#include "serial_state.hpp"
/******************************************************************************
 * Copyright (c) 2011-2018, NVIDIA CORPORATION.  All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *     * Redistributions of source code must retain the above copyright
 *       notice, this list of conditions and the following disclaimer.
 *     * Redistributions in binary form must reproduce the above copyright
 *       notice, this list of conditions and the following disclaimer in the
 *       documentation and/or other materials provided with the distribution.
 *     * Neither the name of the NVIDIA CORPORATION nor the
 *       names of its contributors may be used to endorse or promote products
 *       derived from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
 * WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL NVIDIA CORPORATION BE LIABLE FOR ANY
 * DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
 * (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 * LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
 * ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 ******************************************************************************/
template <
  int ACTIVE_CHANNELS,
  int NUM_BINS,
  typename PixelType>
double run_smem_atomics(
    PixelType* image,
    int width,
    int height,
    unsigned int* d_hist,
    bool warmup)
{
  enum
  {
    NUM_PARTS = 1024
  };


  //dim3 block(32, 4);
  //dim3 grid(16, 16);
  //int total_blocks = grid.x * grid.y;
  const int total_blocks = 256;

  auto start = std::chrono::steady_clock::now();

  unsigned int *part_hist = (unsigned int *) malloc (total_blocks * NUM_PARTS * sizeof(unsigned int));
  if(!part_hist)throw std::bad_alloc();
  SerialWork work;
  {
    // FM-3: OMP kernel was launched as (total_blocks teams, 128 threads/team)
    // with per-team `smem`. Iterate the full (g, t) grid explicitly; smem
    // lives at team scope.
    const int nx = 512;
    const int ny = 64;
    const int nt = 128;
    for (int g = 0; g < total_blocks; g++) {
      unsigned int smem[ACTIVE_CHANNELS * NUM_BINS + 3];
      unsigned int* out = part_hist + g*NUM_PARTS;
      for (int t = 0; t < nt; ++t)
        for (int i = t; i < ACTIVE_CHANNELS * NUM_BINS + 3; i += nt)
        { smem[i] = 0; ++work.clears; }
      for (int t = 0; t < nt; t++) {
        ++work.lanes;
        int gid = g * nt + t;
        int x = gid % nx;
        int y = gid / nx;

        // process pixels (updates our group's partial histogram in gmem)
        for (int col = x; col < width; col += nx)
        {
          for (int row = y; row < height; row += ny)
          {
            PixelType pixel = image[row * width + col];
            ++work.pixels;

            unsigned int bins[ACTIVE_CHANNELS];
            DecodePixel<NUM_BINS>(pixel, bins);

            for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL) {
              smem[(NUM_BINS * CHANNEL) + bins[CHANNEL] + CHANNEL]++;
            }
          }
        }
      }
      // Barrier: all lanes' additions finish before any lane publishes.
      for (int t = 0; t < nt; ++t)
      for (int i = t; i < NUM_BINS; i += nt)
      {
        for (int CHANNEL = 0; CHANNEL < ACTIVE_CHANNELS; ++CHANNEL)
        { out[i + NUM_BINS * CHANNEL] = smem[i + NUM_BINS * CHANNEL + CHANNEL]; ++work.publishes; }
      }
    }

#ifdef DEBUG
    printf("partial histogram:\n");
    for (int g = 0; g < total_blocks; ++g)
      for (int i = 0; i < ACTIVE_CHANNELS * NUM_BINS; ++i)
        printf("%u\n", part_hist[g*NUM_PARTS+i]);
#endif


    for (int i = 0; i < ACTIVE_CHANNELS * NUM_BINS; i++)
    {
      unsigned int total = 0;
      for (int j = 0; j < total_blocks; j++)
      { total += part_hist[i + NUM_PARTS * j]; ++work.reductions; }

      d_hist[i] = total;
    }
  }
  auto computed = std::chrono::steady_clock::now();
  // Optional complete-state I/O is outside timing; allocation, computation and
  // free retain their original timed work, measured in two real intervals.
  serial_observe(part_hist,d_hist,sizeof(PixelType)==1?1:(sizeof(PixelType)==4?2:3),
                 1,width,height,ACTIVE_CHANNELS,NUM_BINS,warmup,work);
  auto releasing = std::chrono::steady_clock::now();
  free(part_hist);
  auto end = std::chrono::steady_clock::now();
  std::chrono::duration<double> elapsed_seconds = (computed-start)+(end-releasing);
  float elapsed_millis = elapsed_seconds.count()  * 1000;
  return elapsed_millis;
}

