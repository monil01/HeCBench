#ifndef MCPR_IO_H
#define MCPR_IO_H
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <cerrno>
#include <climits>
#include <string>
#include <fstream>
#include <vector>
#include <random>
#include <cctype>

[[maybe_unused]] static bool positive_repeat(const char* text,int& value) {
  char* end; errno=0;
  long n=strtol(text,&end,10);
  if(errno || !*text || *end || n<1 || n>INT_MAX) return false;
  value=(int)n; return true;
}
static bool load_csv(const char* path,int n,int K,std::vector<double>& values) {
  std::ifstream input(path);
  if(!input) return false;
  values.resize((size_t)n*K);
  std::string line;
  for(int row=0;row<n;++row) {
    if(!std::getline(input,line)) return false;
    const char* cursor=line.c_str();
    for(int k=0;k<K;++k) {
      char* end; errno=0;
      double value=strtod(cursor,&end);
      if(end==cursor || errno || !std::isfinite(value)) return false;
      values[(size_t)row*K+k]=value;
      cursor=end;
      while(*cursor && std::isspace((unsigned char)*cursor)) ++cursor;
      if(k<K-1) { if(*cursor!=',') return false; ++cursor; }
      else if(*cursor) return false;
    }
  }
  while(std::getline(input,line))
    for(char c:line) if(!std::isspace((unsigned char)c)) return false;
  return true;
}
static std::vector<double> normal_draws(int M,int K) {
  std::vector<double> rands((size_t)M*K);
  std::mt19937 gen(19937);
  std::normal_distribution<double> norm_dist(0.0,1.0);
  for(size_t i=0;i<rands.size();++i) rands[i]=norm_dist(gen);
  return rands;
}
static std::vector<double> transpose(const std::vector<double>& input,int width,int height) {
  std::vector<double> output(input.size());
  for(int yIndex=0;yIndex<height;++yIndex)
    for(int xIndex=0;xIndex<width;++xIndex) {
      int index_in=xIndex+width*yIndex;
      int index_out=yIndex+height*xIndex;
      output[index_out]=input[index_in];
    }
  return output;
}
[[maybe_unused]] static void write_array(FILE* file,const std::vector<double>& values) {
  if(fwrite(values.data(),sizeof(double),values.size(),file)!=values.size()) {
    fprintf(stderr,"capture write failed\n"); std::exit(2);
  }
}
#endif
