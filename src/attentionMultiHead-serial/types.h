#pragma once
#include <cstdint>
struct Shape {int repeat,beams,heads,dim,steps;float scale;};
extern std::uint64_t production_calls;
void mha_serial(const float*,const float*,const float*,int,int,int,int,int,float,int,float*,int);
void mha_reference(const float*,const float*,const float*,int,int,int,int,int,float,int,float*);
