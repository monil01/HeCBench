#ifndef COMPUTE_SCORE_KERNELS_H
#define COMPUTE_SCORE_KERNELS_H
unsigned long mulfp(unsigned long weight,unsigned int freq);
void score_compute(const unsigned int *stream1,const unsigned int *stream2,
 const unsigned long *weights,const unsigned int *bloom,unsigned int groups,
 unsigned int *high,unsigned int *low);
void score_reduce(const unsigned long *info,const unsigned int *high,
 const unsigned int *low,unsigned int documents,unsigned long *scores);
#endif
