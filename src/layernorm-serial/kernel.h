#pragma once
void layernorm_forward_kernel(float*__restrict out,
                              float*__restrict mean,
                              float*__restrict rstd,
                              const float*__restrict inp,
                              const float*__restrict weight,
                              const float*__restrict bias,
                              int B, int T, int C,
                              int block_size);
