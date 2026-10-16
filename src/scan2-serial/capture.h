#ifndef SCAN2_CAPTURE_H
#define SCAN2_CAPTURE_H
struct ScanBuffers;
void scan_capture(const float *input,const float *reference,unsigned length,
                  unsigned repeats,const ScanBuffers& buffers);
#endif
