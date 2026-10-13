#include "fem.h"

/* some very basic memory allocation routines */

/* row major storage for a 2D matrix array */
double **BuildMatrix(int Nrows, int Ncols){
  int n;
  double **A = (double**) calloc(Nrows, sizeof(double*));

  A[0] = (double*) calloc(Nrows*Ncols, sizeof(double));

  for(n=1;n<Nrows;++n){
    A[n] = A[n-1]+ Ncols;
  }

  return A;
}
    
double *BuildVector(int Nrows){

  double *A = (double*) calloc(Nrows, sizeof(double));

  return A;
}

/* row major storage for a 2D matrix array */
int **BuildIntMatrix(int Nrows, int Ncols){
  int n;
  int **A = (int**) calloc(Nrows, sizeof(int*));

  A[0] = (int*) calloc(Nrows*Ncols, sizeof(int));

  for(n=1;n<Nrows;++n){
    A[n] = A[n-1]+ Ncols;
  }

  return A;
}

int *BuildIntVector(int Nrows){

  int *A = (int*) calloc(Nrows, sizeof(int));

  return A;
}

double *DestroyVector(double *v){
  free(v);
  return NULL;
}

double **DestroyMatrix(double **A){
  free(A[0]);
  free(A);

  return NULL;
}

int *DestroyIntVector(int *v){
  free(v);
  return NULL;
}

int **DestroyIntMatrix(int **A){
  free(A[0]);
  free(A);

  return NULL;
}
