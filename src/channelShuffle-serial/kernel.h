#ifndef CHANNEL_SHUFFLE_KERNEL_H
#define CHANNEL_SHUFFLE_KERNEL_H
void channel_shuffle_nchw_kernel(int n_batches, int groups, int group_channels,
                                int spatial, const float* x, float* y);
void channel_shuffle_nhwc_kernel(int outer, int groups, int group_channels,
                                const float* x, float* y);
bool channel_shuffle_nchw(float*, int, int, int, int, float*, long&, int);
bool channel_shuffle_nhwc(float*, int, int, int, int, float*, long&, int);
#endif
