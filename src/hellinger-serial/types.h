#ifndef HELLINGER_TYPES_H
#define HELLINGER_TYPES_H
#include <cmath>
#ifdef DOUBLE_PRECISION
#define SQRT sqrt
#define FABS fabs
#define FP double
#else
#define SQRT sqrtf
#define FABS fabsf
#define FP float
#endif
constexpr int m_size=768*8;
constexpr int M=m_size/8;
constexpr int N=m_size/4;
constexpr int P=m_size/2;
void hellinger(const FP*,const FP*,FP*,int,int,int);
bool source_verify(FP*,FP*,FP*,FP*);
#endif
