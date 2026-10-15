#ifndef ASMOOTH_SERIAL_FILTER_H
#define ASMOOTH_SERIAL_FILTER_H
void choose_boxes(int,int,int,int,const float*,int*,float*);
void normalize_image(int,int,float*,const float*);
void resmooth_image(int,int,const float*,const int*,float*);
#endif
