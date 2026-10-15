#pragma once
struct Graph {
  int n,e;
  const int* ptr;
  const int* ind;
  const float* val;
};
extern unsigned long long stage_calls[4];
void fill_stage(int,float*,bool,float);
void row_stage(const Graph&,const float*,float*,bool);
void intersection_stage(const Graph&,const float*,const float*,float*,float*,bool);
void final_stage(const Graph&,const float*,const float*,float*);
void source_cpu(const Graph&,bool,float*,float*,float*,float*,float*);
void save_field(const char*,const char*,const void*,unsigned long long);
