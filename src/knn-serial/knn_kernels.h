#ifndef KNN_KERNELS_H
#define KNN_KERNELS_H
void knn_distance(const float*,int,const float*,int,int,float*);
void knn_select(float*,int*,int,int,int);
void knn_sqrt(float*,int,int);
void knn_pipeline(const float*,int,const float*,int,int,int,float*,int*);
bool knn_serial(const float*,int,const float*,int,int,int,float*,int*);
#endif
