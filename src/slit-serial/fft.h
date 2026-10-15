#ifndef SLIT_SERIAL_FFT_H
#define SLIT_SERIAL_FFT_H
#include <complex>
#include <vector>
void fft1d(std::complex<double>* data,int n);
void fft2d(std::vector<std::complex<double>>& data,std::vector<std::complex<double>>& column,int n);
void make_double_slit(std::vector<std::complex<double>>& input,std::vector<double>& real_input,int n);
bool check_output(const double* actual,const double* expected,size_t count);
void source_reference(double* input,double* output,int n);
void slit_observe(const char* field,const void* data,size_t bytes);
#endif
