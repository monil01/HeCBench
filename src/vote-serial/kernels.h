// Scalar full-mask 32-lane vote model; original CUDA API semantics, no runtime.
#pragma once
void vote_any_step(const unsigned int *input,unsigned int *result);
void vote_all_step(const unsigned int *input,unsigned int *result);
void vote_mixed_step(bool *info);
