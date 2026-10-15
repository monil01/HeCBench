#ifndef CHANNEL_SHUFFLE_REFERENCE_H
#define CHANNEL_SHUFFLE_REFERENCE_H
void ChannelShuffleNCHWKernel_cpu(int, int, int, int, const float*, float*);
void ChannelShuffleNHWCKernel_cpu(int, int, int, const float*, float*);
bool ChannelShuffleNCHW_cpu(float*, int, int, int, int, float*, long&, int);
bool ChannelShuffleNHWC_cpu(float*, int, int, int, int, float*, long&, int);
#endif
