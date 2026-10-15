#pragma once
#define L_max 64
double B(int l);
double U(int l);
double C(int l);
double alpha(int l, const double* dftab, const double* ftab);
double Omega(int l, int m, int n, const double* dftab, const double* ftab);
double Sum_Omega(int l, const double* c, const double* dftab, const double* ftab);
double Sum_NL(int l, const double* c);
void RHS_f(const double* dftab, const double* ftab, double t, const double* c, double* rhs);
