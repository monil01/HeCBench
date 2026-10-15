// Copyright © 2019 Intel Corporation
// SPDX-License-Identifier: MIT
#include "mandel.hpp"
#include "state_io.h"
#include <cstdio>
#include <cstring>
#include <string>

static void Usage(const char* program){
  std::cout<<" Incorrect parameters\n Usage: "<<program<<" <repeat>\n\n";
}
int main(int argc,char*argv[]){
  if(argc!=2){Usage(argv[0]);return 1;}
  try{
    std::size_t used=0;int repetitions=std::stoi(argv[1],&used);
    if(used!=std::strlen(argv[1])||repetitions<=0){Usage(argv[0]);return 1;}
    MandelParallel m_par(row_size,col_size,max_iterations);
    MandelSerial m_ser(row_size,col_size,max_iterations);
    m_par.Evaluate(); // Original untimed warmup: never omitted.
    double kernel_time=0;
    common::MyTimer t_par;
    for(int i=0;i<repetitions;++i)kernel_time+=m_par.Evaluate();
    common::Duration parallel_time=t_par.elapsed();
    m_par.Print();
    common::MyTimer t_ser;
    m_ser.Evaluate();
    common::Duration serial_time=t_ser.elapsed();
    std::cout<<std::setw(20)<<"serial time: "<<serial_time.count()<<"s\n";
    std::cout<<std::setw(20)<<"Average parallel time: "<<(parallel_time/repetitions).count()*1e3<<" ms\n";
    std::cout<<std::setw(20)<<"Average kernel execution time: "<<kernel_time/repetitions*1e3<<" ms\n";
    m_par.Verify(m_ser);
    if(!mandelbrot_state(m_par,m_ser,repetitions)){std::cout<<"Failure\n";return 1;}
  }catch(const std::exception& error){
    std::cout<<"Failure\n";std::cerr<<error.what()<<"\n";return 1;
  }
  std::cout<<"Success\n";return 0;
}
