#ifndef HYPTERM_SERIAL_H
#define HYPTERM_SERIAL_H
#include <climits>
#include <limits>
static_assert(sizeof(double)==8&&CHAR_BIT==8&&std::numeric_limits<double>::is_iec559,"Original FP64 ABI required");
void hypterm_1 (double * __restrict flux_0,
                double * __restrict flux_1,
                double * __restrict flux_2,
                double * __restrict flux_3,
                double * __restrict flux_4,
                const double * __restrict cons_1,
                const double * __restrict cons_2,
                const double * __restrict cons_3,
                const double * __restrict cons_4, 
                const double * __restrict q_1,
                const double * __restrict q_2,
                const double * __restrict q_3,
                const double * __restrict q_4,
                double dxinv0, double dxinv1, double dxinv2,
                int L, int M, int N);
void hypterm_2 (double * __restrict flux_0,
                double * __restrict flux_1,
                double * __restrict flux_2,
                double * __restrict flux_3,
                double * __restrict flux_4,
                const double * __restrict cons_1,
                const double * __restrict cons_2,
                const double * __restrict cons_3,
                const double * __restrict cons_4, 
                const double * __restrict q_1,
                const double * __restrict q_2,
                const double * __restrict q_3,
                const double * __restrict q_4,
                double dxinv0, double dxinv1, double dxinv2,
                int L, int M, int N);
void hypterm_3 (double * __restrict flux_0,
                double * __restrict flux_1,
                double * __restrict flux_2,
                double * __restrict flux_3,
                double * __restrict flux_4,
                const double * __restrict cons_1,
                const double * __restrict cons_2,
                const double * __restrict cons_3,
                const double * __restrict cons_4, 
                const double * __restrict q_1,
                const double * __restrict q_2,
                const double * __restrict q_3,
                const double * __restrict q_4,
                double dxinv0, double dxinv1, double dxinv2,
                int L, int M, int N);
extern "C" void reference(double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,int);
extern "C" void offload(double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double*,double,double,double,int,int,int,int);
#endif
