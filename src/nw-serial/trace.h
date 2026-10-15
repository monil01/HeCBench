#pragma once
#include <cstdio>
// Literal source traceback on defined steps. Nonzero means source would leave
// its matrix or IO failed; never manufacture a corrected biological alignment.
int nw_trace(FILE *f,const int *output,const int *reference,int stride,int penalty);
