// Copyright © 2019 Intel Corporation
// SPDX-License-Identifier: MIT
#pragma once
#include <climits>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "util.hpp"

constexpr int row_size=1080;
constexpr int col_size=1920;
constexpr int max_iterations=100;
struct ComplexF {float real;float imag;};

struct MandelParameters {
  int row_count_;
  int col_count_;
  int max_iterations_;
  MandelParameters(int row_count,int col_count,int max_iterations)
      :row_count_(row_count),col_count_(col_count),max_iterations_(max_iterations){}
  int row_count()const{return row_count_;}
  int col_count()const{return col_count_;}
  int max_iterations()const{return max_iterations_;}
  float ScaleRow(int i)const{return -1.5f+(i*(2.0f/row_count_));}
  float ScaleCol(int i)const{return -1.0f+(i*(2.0f/col_count_));}
  int Point(const ComplexF& c)const{
    int count=0;
    ComplexF z={0,0};
    for(int i=0;i<max_iterations_;++i){
      auto r=z.real;
      auto im=z.imag;
      if(((r*r)+(im*im))>=4.0f)break;
      z.real=r*r-im*im+c.real;
      z.imag=2*r*im+c.imag;
      count++;
    }
    return count;
  }
};

class Mandel {
  MandelParameters p_;
  std::vector<int> data_;
public:
  Mandel(int rows,int cols,int iterations):p_(rows,cols,iterations){
    if(rows<=0||cols<=0||rows>INT_MAX/cols)throw std::runtime_error("Invalid matrix size");
    data_.resize(static_cast<std::size_t>(rows)*cols);
  }
  MandelParameters GetParameters()const{return p_;}
  int* data(){return data_.data();}
  const int* data()const{return data_.data();}
  void SetValue(int i,int j,float value){data_[i*p_.col_count_+j]=value;}
  int GetValue(int i,int j)const{return data_[i*p_.col_count_+j];}
  void Print()const{
    if(p_.row_count()>128||p_.col_count()>128){std::cout<<"No Print() output due to size too large"<<std::endl;return;}
    for(int i=0;i<p_.row_count();++i){for(int j=0;j<p_.col_count();++j){
      std::cout<<std::setw(1)<<((GetValue(i,j)>=p_.max_iterations())?"x":" ");
      }
      std::cout<<std::endl;
    }
  }
  void Verify(const Mandel& other)const{
    if(other.p_.row_count()!=p_.row_count()||other.p_.col_count()!=p_.col_count()){
      std::cout<<"Fail verification - matrix size is different"<<std::endl;
      throw std::runtime_error("Verification failure");
    }
    int diff=0;
    for(int i=0;i<p_.row_count();++i)for(int j=0;j<p_.col_count();++j)
      if(other.GetValue(i,j)!=GetValue(i,j))++diff;
    double tolerance=0.05;
    double ratio=(double)diff/(double)(p_.row_count()*p_.col_count());
    if(ratio>tolerance){std::cout<<"Fail verification - diff larger than tolerance"<<std::endl;throw std::runtime_error("Verification failure");}
  }
};
class MandelSerial:public Mandel {
  unsigned long long calls_=0;
public:
  MandelSerial(int rows,int cols,int iterations):Mandel(rows,cols,iterations){}
  void Evaluate();
  unsigned long long calls()const{return calls_;}
};
class MandelParallel:public Mandel {
  unsigned long long calls_=0;
public:
  MandelParallel(int rows,int cols,int iterations):Mandel(rows,cols,iterations){}
  double Evaluate();
  unsigned long long calls()const{return calls_;}
};
// Default observer is a separate no-op TU. Private source auditing replaces
// only that post-kernel observer, never the production arithmetic.
void mandel_after_evaluate(const MandelParallel&);
