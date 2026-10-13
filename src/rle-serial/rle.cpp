#include "rle.h"

int encode(const int *input, int size, int *keys, int *lengths)
{
    int runs = 0;
    for (int i = 0; i < size; ++i) {
        const int value = input ? input[i] : 1;
        if (i == 0 || value != keys[runs - 1]) {
            keys[runs] = value;
            lengths[runs] = 1;
            ++runs;
        } else {
            ++lengths[runs - 1];
        }
    }
    return runs;
}
