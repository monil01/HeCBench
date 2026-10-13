#ifndef MINIDGS_FEM_H
#define MINIDGS_FEM_H
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include "Mesh.h"
double **BuildMatrix(int,int);
double *BuildVector(int);
int **BuildIntMatrix(int,int);
int *BuildIntVector(int);
double **DestroyMatrix(double **);
int **DestroyIntMatrix(int **);
Mesh *ReadMesh3d(char *);
void GeometricFactors3d(Mesh *,int,double *,double *,double *,double *,double *,double *,double *,double *,double *,double *);
void Normals3d(Mesh *,int,double *,double *,double *,double *);
void FacePair3d(Mesh *);
void BuildMaps3d(Mesh *);
void StartUp3d(Mesh *);
double InitCPU3d(Mesh *,int);
void cpu_set_data3d(Mesh *,double *,double *,double *,double *,double *,double *);
void cpu_get_data3d(Mesh *,double *,double *,double *,double *,double *,double *);
void MaxwellsRHS3d(Mesh *,float,float,float);
void MaxwellsRun3d(Mesh *,double,double,bool);
void CheckStage(Mesh *,const float *,const float *,float,float,float);
void CheckOperators(Mesh *);
void DestroyMesh(Mesh *);
#endif
