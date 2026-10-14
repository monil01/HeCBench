// Test-only independent Gaussian/Laplace mathematics; never linked by main.
#ifndef XLQC_MATH_ORACLE_H
#define XLQC_MATH_ORACLE_H
void oracle_init();
long double oracle_boys(unsigned m,long double x);
long double oracle_eri(const double *a,const double *b,const double *c,const double *d);
long double oracle_overlap(const double *a,const double *b);
long double oracle_kinetic(const double *a,const double *b);
long double oracle_attraction(const double *a,const double *b,const double *centre);
void oracle_eigen(const long double *matrix,unsigned n,long double *values,long double *vectors);
#endif
