// Same include ordering as original OMP/CUDA main; test the actual overload set.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <random>
#include <type_traits>
int main(){
 static_assert(std::is_same<decltype(abs(0.5)),double>::value,"Unqualified source abs(double) must not truncate to int on selected host");
 static_assert(std::is_same<decltype(abs(-127)),int>::value,"source integer abs");
 static_assert(std::is_same<decltype(fabs(0.5f)),float>::value,"FP32 overload before widening");
 static_assert(std::is_same<decltype(fmax(0.5f,1.f)),float>::value,"FP32 fmax overload");
 printf("PASS abs(double)=double; abs(int)=int; fabs(float)=float; fmax(float,float)=float; abs(0.5)=%.1f\n",abs(0.5));
}
