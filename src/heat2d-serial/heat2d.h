#pragma once
// Original OMP CPU control and complete serial production stencil.
void reference(float*,const float*,float,float,int,int);
void dev_lapl_iter(float*,const float*,float,float,int,int);
