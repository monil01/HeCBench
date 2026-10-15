#pragma once
void lb_keogh_serial(const float *subject,const float *avgs,const float *stds,
                     float *lb,const float *lower,const float *upper,int M,int N);
