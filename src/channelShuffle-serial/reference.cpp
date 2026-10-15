// Literal float specialization of channelShuffle-cuda/reference.h.
// Only templates and OpenMP pragmas removed. See LICENSE and README.md.
#include "reference.h"
void ChannelShuffleNCHWKernel_cpu(
    const int N,
    const int G,
    const int K,
    const int HxW,
    const float* X,
          float* Y)
{
  const int C = G * K;
  for (int n = 0; n < N; n++)
    for (int c = 0; c < C; c++)
      for (int s = 0; s < HxW; s++)
        Y[(n * C + c) * HxW + s] = X[(n * C + (c % G) * K + c / G) * HxW + s];
}

void ChannelShuffleNHWCKernel_cpu(const int O, const int G, const int K, const float* X, float* Y)
{
  const int C = G * K;
  for (int o = 0; o < O; o++)
    for (int i = 0; i < C; i++)
      Y[o*C + i] = X[o*C + (i % G) * K + i / G];
}

bool ChannelShuffleNCHW_cpu(float *X, int N, int C, int G, int numel, float *Y,
                         long &time, int repeat)
{
  (void) time; (void) repeat;
  if (C % G != 0 || numel < N * C) return false;
  const int K = C / G;
  const int HxW = numel / (N * C);
  ChannelShuffleNCHWKernel_cpu(N, G, K, HxW, X, Y);
  return true;
}

bool ChannelShuffleNHWC_cpu(float *X, int N, int C, int G, int numel, float *Y,
                         long &time, int repeat)
{
  (void) time;
  if (C % G != 0 || numel < N * C) return false;
  const int K = C / G;
  const int HxW = numel / (N * C);
  const int O = N * HxW;
  if (C <= 32) {
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNHWCKernel_cpu(O, G, K, X, Y);
  } else if (C <= 128) {
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNHWCKernel_cpu(O, G, K, X, Y);
  } else if (C <= 512) {
    for (int i = 0; i < repeat; i++)
      ChannelShuffleNHWCKernel_cpu(O, G, K, X, Y);
  }
  return true;
}
