#pragma once
#include <cstdint>
void upsample_forward1(float*, const float*, int, int, int, int, int);
void upsample_forward2(float*, const float*, int, int, int, int, int, int);
void upsample_backward1(float*, const float*, int, int, int, int, int);
void upsample_backward2(float*, const float*, int, int, int, int, int, int);
