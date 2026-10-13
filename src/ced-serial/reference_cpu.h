#pragma once
#include <vector>
#include <algorithm>
extern std::vector<unsigned char> reference_gaussian, reference_sobel, reference_nonmax;
void run_cpu_reference(unsigned char*, unsigned char*, unsigned char*, int, int, int, int);
