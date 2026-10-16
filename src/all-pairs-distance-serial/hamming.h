#ifndef SERIAL_ALL_PAIRS_HAMMING_H
#define SERIAL_ALL_PAIRS_HAMMING_H
#include <stdint.h>
#define INSTANCES 224
#define ATTRIBUTES 4096
void hamming(const unsigned char *data, int *distance);
uint64_t hamming_calls(void);
#endif
