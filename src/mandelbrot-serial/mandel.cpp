// Copyright © 2019 Intel Corporation
// SPDX-License-Identifier: MIT
#include "mandel.hpp"

void MandelSerial::Evaluate(){
  MandelParameters p=GetParameters();
  for(int i=0;i<p.row_count();++i){
    for(int j=0;j<p.col_count();++j){
      ComplexF c={p.ScaleRow(i),p.ScaleCol(j)};
      SetValue(i,j,p.Point(c));
    }
  }
  ++calls_;
}
double MandelParallel::Evaluate(){
  MandelParameters p=GetParameters();
  const int rows=p.row_count();
  const int cols=p.col_count();
  auto b=data();
  common::MyTimer t_ker;
  // Literal source OMP work, including EVERY logical row and column.
  for(int i=0;i<rows;i++)
    for(int j=0;j<cols;j++)
      b[i*cols+j]=p.Point({p.ScaleRow(i),p.ScaleCol(j)});
  common::Duration kernel_time=t_ker.elapsed();
  ++calls_;
  mandel_after_evaluate(*this);
  return kernel_time.count();
}
