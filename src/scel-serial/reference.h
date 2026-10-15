#pragma once
namespace source_cpu {
float sigmoid_xent_forward(float,float);
float sigmoid_partition(float);
float sigmoid_xent_forward_with_log_d_trick(float,float);
float unjoined_sigmoid_xent_forward(float,float);
void reference(int outer,int inner,bool logD,bool unjoined,const float* x,const float* y,float* out);
}
