#include "fft.h"
#include <new>
#include "reference.h"
void source_reference(double* input,double* output,int n) { reference(input,output,n); }
