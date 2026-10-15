#pragma once
namespace source_cpu {
double alpha(int l, const double* dftab, const double* ftab);
double Omega(int l, int m, int n, const double* dftab, const double* ftab);
void RHS_f(const double* dftab, const double* ftab, double t, const double* c, double* rhs);
}
