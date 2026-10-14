#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <chrono>
#include <iostream>
#include <cerrno>
#include <climits>

#include "axhelmSerial.hpp"

#define POLYNOMIAL_DEGREE  7
#define p_Nggeo 7
#define p_G00ID 1
#define p_G01ID 2
#define p_G02ID 3
#define p_G11ID 4
#define p_G12ID 5
#define p_G22ID 6
#define p_GWJID 0

#include "meshBasis.hpp"

// cpu reference 
#include "axhelmReference.cpp"


dfloat *drandAlloc(int Nelem){

  dfloat *v = (dfloat*) calloc(Nelem, sizeof(dfloat));
  if (!v) { perror("Unable to allocate axhelm data"); exit(1); }

  for(int n=0;n<Nelem;++n){
    v[n] = drand48();
  }

  return v;
}

static dfloat axhelmMaxError(int count, const dfloat* actual, const dfloat* expected) {
  dfloat maxDiff = 0;
  for (int n = 0; n < count; ++n) {
    const dfloat diff = fabs(actual[n]-expected[n]);
    if (!std::isfinite(diff)) return INFINITY;
    maxDiff = (maxDiff<diff) ? diff:maxDiff;
  }
  return maxDiff;
}

int main(int argc, char **argv){

  if (argc<4) {
    printf("Usage: ./axhelm Ndim numElements [nRepetitions]\n");
    return 1;
  }

  int values[3];
  for (int n = 0; n < 3; ++n) {
    char* end = nullptr;
    errno = 0;
    long value = strtol(argv[n+1], &end, 10);
    if (errno || end == argv[n+1] || *end || value <= 0 || value > INT_MAX) {
      fprintf(stderr, "Arguments must be positive integers\n");
      return 1;
    }
    values[n] = static_cast<int>(value);
  }
  const int Ndim = values[0];
  const int Nelements = values[1];
  const int Ntests = values[2];
  if ((Ndim != 1 && Ndim != 3) || Nelements > INT_MAX/(512*7)) {
    fprintf(stderr, "Ndim must be 1 or 3 and element count must fit indexing\n");
    return 1;
  }

  const int Nq = POLYNOMIAL_DEGREE + 1;
  const int Np = Nq*Nq*Nq;
  const int offset = Nelements*Np;


  // build element nodes and operators
  dfloat *rV, *wV, *DrV;
  meshJacobiGQ(0,0,POLYNOMIAL_DEGREE, &rV, &wV);
  meshDmatrix1D(POLYNOMIAL_DEGREE, Nq, rV, &DrV);

  std::cout << "word size: " << sizeof(dfloat) << " bytes\n";

  // populate device arrays
  dfloat *ggeo = drandAlloc(Np*Nelements*p_Nggeo);
  dfloat *q    = drandAlloc((Ndim*Np)*Nelements);
  dfloat *Aq   = drandAlloc((Ndim*Np)*Nelements);
  dfloat *Aq_d = drandAlloc((Ndim*Np)*Nelements);

  const dfloat lambda1 = 1.1;
  dfloat *lambda = (dfloat*) calloc(2*offset, sizeof(dfloat));
  for(int i=0; i<offset; i++) {
    lambda[i]        = 1.0;
    lambda[i+offset] = lambda1;
  }

  for(int n=0;n<Ndim;++n){
    dfloat *x = q + n*offset;
    dfloat *Ax = Aq + n*offset; 
    axhelmReference(Nq, Nelements, lambda1, ggeo, DrV, x, Ax);
  }

  auto start = std::chrono::steady_clock::now();
  for (int test = 0; test < Ntests; ++test) {
    axhelmSerial(Ndim, Nelements, offset, ggeo, DrV, lambda, q, Aq_d);
  }

  auto end = std::chrono::steady_clock::now();
  const double elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / Ntests;


  const dfloat maxDiff = axhelmMaxError(Ndim*Np*Nelements, Aq_d, Aq);
  std::cout << "Correctness check: maxError = " << maxDiff << "\n";
  // CUDA source supplies the strict native threshold missing from the OMP
  // driver. A failed check must be visible and return a failing process status.
  const bool passed = maxDiff < 1e-3;
  std::cout << (passed ? "PASS" : "FAIL") << "\n";

  free(ggeo);
  free(q);
  free(Aq);
  free(Aq_d);
  free(lambda);
  free(rV);
  free(wV);
  free(DrV);

  // print statistics
  const dfloat GDOFPerSecond = Ndim*POLYNOMIAL_DEGREE*POLYNOMIAL_DEGREE*POLYNOMIAL_DEGREE*Nelements/elapsed;
  const long long bytesMoved = (Ndim*2*Np+7*Np+2*Np)*sizeof(dfloat); // x, Mx, opa, lambda
  const double bw = bytesMoved*Nelements/elapsed;
  double flopCount = Ndim*Np*12*Nq;
  if(Ndim == 1) flopCount += 22*Np;
  if(Ndim == 3) flopCount += 69*Np;
  double gflops = flopCount*Nelements/elapsed;
  std::cout << " NRepetitions=" << Ntests
    << " Ndim=" << Ndim
    << " N=" << POLYNOMIAL_DEGREE
    << " Nelements=" << Nelements
    << " elapsed time=" << elapsed
    << " GDOF/s=" << GDOFPerSecond
    << " GB/s=" << bw
    << " GFLOPS/s=" << gflops
    << "\n";
  return passed ? 0 : 1;
}
