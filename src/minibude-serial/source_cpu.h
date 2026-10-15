#pragma once
#include "bude.h"
void source_cpu(size_t teams,int block,size_t ntypes,size_t nposes,
 size_t natlig,size_t natpro,const Atom *protein,const Atom *ligand,
 const float *t0,const float *t1,const float *t2,const float *t3,
 const float *t4,const float *t5,const FFParams *forcefield,float *energies);
