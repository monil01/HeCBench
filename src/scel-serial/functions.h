#pragma once
float sigmoid_xent_forward(float lgt,float tgt);
float sigmoid_partition(float lgt);
float sigmoid_xent_forward_with_log_d_trick(float lgt,float tgt);
float unjoined_sigmoid_xent_forward(float lgt,float tgt);
