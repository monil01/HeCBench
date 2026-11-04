/* (C)2007 University of Illinois. Original mriQ binary field order/API. */
#ifndef MRIQ_FILE_H
#define MRIQ_FILE_H
extern "C" {
void inputData(char* name,int* numK,int* numX,float** kx,float** ky,float** kz,
               float** x,float** y,float** z,float** phiR,float** phiI);
void outputData(char* name,float* real,float* imag,int numX);
}
#endif
