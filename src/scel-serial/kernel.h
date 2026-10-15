#pragma once
void SigmoidCrossEntropyWithLogitsKernel(int outer_size,int inner_size,
  bool log_D_trick,bool unjoined_lr_loss,const float* logits,const float* targets,float* out);
