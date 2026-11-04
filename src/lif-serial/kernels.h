#pragma once
#include <cstddef>
void test(size_t numNeurons,int neurons_per_item,float dt,float *encode_result,
          float *voltage_array,float *reftime_array,float tau_rc,float tau_ref,
          float *bias,float *gain,float *spikes);
