#ifndef SOFTMAX_ONLINE_SOURCE_CPU_H
#define SOFTMAX_ONLINE_SOURCE_CPU_H
void source_softmax(int kind, float* out, const float* in, int rows, int cols,
                    int block);
#endif
