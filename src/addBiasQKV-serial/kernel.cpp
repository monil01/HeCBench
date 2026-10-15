/* Copyright (c) 2019-2023, NVIDIA CORPORATION. All rights reserved.
 * Licensed under the Apache License, Version 2.0; see LICENSE. */
#include "kernel.h"
#include "reference.h"
// Scalar grid.x=m, block=(size/4,heads,3). Four FP8 loads, two BF16
// bias pairs, separately rounded multiply/add/multiply, four output stores.
void kernel(uint8_t* out,const uint8_t* in,const uint16_t* bias,
            const float* input_scale,const float* output_scale,
            int m,int heads,int size,Work& work) {
  const int hidden=heads*size;
  for(int block=0;block<m;++block)
    for(int z=0;z<3;++z)
      for(int y=0;y<heads;++y)
        for(int x=0;x<size/4;++x) {
          const int src_id=z*(hidden/4)+y*(size/4)+x;
          const int dst_id=y*3*(size/4)+z*(size/4)+x;
          float values[4];
          for(int j=0;j<4;++j)
            values[j]=ref::bf16_round(ref::fp8_e4m3_to_f32(in[block*3*hidden+4*src_id+j],false));
          const float is=ref::bf16_round(*input_scale),os=ref::bf16_round(*output_scale);
          for(int j=0;j<4;++j) {
            float v=ref::bf16_round(values[j]*is);
            v=ref::bf16_round(v+ref::bf16_to_f32(bias[4*src_id+j]));
            v=ref::bf16_round(v*os);
            out[block*3*hidden+4*dst_id+j]=ref::f32_to_fp8_e4m3(v,false);
          }
          ++work.lanes; work.words+=4;
        }
  ++work.calls;
}
