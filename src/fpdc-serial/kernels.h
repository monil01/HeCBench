#ifndef FPDC_KERNELS_H
#define FPDC_KERNELS_H
using ull = unsigned long long;
int clzll(ull value);
void CompressionKernel(int nTeams,int nThreads,int dimensionality,
                       const ull *input,char *output,const int *cut,int *end_offsets);
#endif
