// NVIDIA2019 Apache-2.0 derived source; full original notice in LICENSE.source.
#include "pipeline.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
using matrix=std::vector<std::vector<float>>;

static int positive(const char* text) {
  errno=0;char* end=nullptr;long v=std::strtol(text,&end,10);
  if(errno||!*text||*end||v<=0||v>INT_MAX)throw std::invalid_argument("positive integer <= INT_MAX required");
  return int(v);
}
static void run_mode(const Graph& g,int iteration,bool weighted,const char* capture) {
  std::vector<float> wi(g.e),ws(g.e),wj(g.e),work(g.n),observed_fill(capture?g.e:0);
  unsigned long long before[4];for(int k=0;k<4;++k)before[k]=stage_calls[k];
  auto start=std::chrono::steady_clock::now();
  for(int i=0;i<iteration;++i) {
    fill_stage(g.e,wj.data(),weighted,1.f);
    fill_stage(g.e,wi.data(),false,0.f);
    if(capture&&i==iteration-1)std::copy(wj.begin(),wj.end(),observed_fill.begin());
    row_stage(g,wj.data(),work.data(),weighted);
    intersection_stage(g,wj.data(),work.data(),wi.data(),ws.data(),weighted);
    final_stage(g,wi.data(),ws.data(),wj.data());
  }
  auto end=std::chrono::steady_clock::now();
  auto time=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
  std::cout<<"Average execution time of kernels: "<<(time*1e-9f)/iteration<<" (s)\n";
  for(int k=0;k<4;++k) {
    unsigned long long count=stage_calls[k]-before[k],expected=static_cast<unsigned long long>(iteration)*(k==0?2:1);
    if(count!=expected)throw std::runtime_error("physical source stage count mismatch");
    std::printf("physical mode=%d stage=%d calls=%llu\n",weighted,k,count);
  }
  if(capture) {
    const char* tag=weighted?"weighted":"unweighted";
    auto save=[&](const char* field,const float* a,size_t n) {
      std::string name=std::string(tag)+"_"+field+".f32";
      save_field(capture,name.c_str(),a,n*sizeof(float));
    };
    save("fill",observed_fill.data(),g.e);save("work",work.data(),g.n);
    save("i",wi.data(),g.e);save("s",ws.data(),g.e);save("j",wj.data(),g.e);
  }
#ifdef DEBUG
  const double expected_w[6]={0.306667,0,3.680000,1.380000,0.788571,0.460000};
  const double expected_u[6]={0.230000,0,3.680000,1.380000,0.920000,0.460000};
  double total=0;
  for(int j=0;j<6;++j)total+=std::fabs(wj[j]-(weighted?expected_w[j]:expected_u[j]));
  float error=total;
  if(error>1e-5) {
    for(int j=0;j<g.e;++j)std::printf("wj: %d %f\n",j,wj[j]);
    std::printf("FAIL\n");
  } else std::printf("PASS\n");
#endif
}
static int driver(int argc,char**argv) {
  matrix M;int iteration;
#ifdef DEBUG
  (void)argc;(void)argv;
  iteration=10;
  M={{0,0,0,1},{5,8,0,0},{0,0,3,0},{0,6,0,1}};
#else
  if(argc!=4){std::printf("Usage: %s <rows> <cols> <iteration>\n",argv[0]);return 1;}
  int input_rows=positive(argv[1]),input_cols=positive(argv[2]);iteration=positive(argv[3]);
  // Also keep the terminating signed grid-stride increment defined, not merely
  // the rounded launch size. No effect on original1024x512 or repeat domain.
  if(input_cols>input_rows||static_cast<unsigned long long>(input_rows)*input_cols>(INT_MAX-255)/2)
    throw std::invalid_argument("source requires cols<=rows and safe signed launch/index arithmetic");
  std::srand(2);
  std::vector<float> rowElems(input_cols);
  for(int r=0;r<input_rows;++r) {
    for(int c=0;c<input_cols;++c)rowElems[c]=std::rand()%10;
    M.push_back(rowElems);
  }
#endif
  int rows=M.size(),cols=M[0].size();
  std::printf("Number of matrix rows and cols: %d %d\n",rows,cols);
  std::vector<float> val;
  std::vector<int> ptr={0},ind;
  int nnz=0;
  for(int r=0;r<rows;++r) {
    for(int c=0;c<cols;++c)if(M[r][c]!=float(0)){val.push_back(M[r][c]);ind.push_back(c);++nnz;}
    ptr.push_back(nnz);
  }
  if(nnz==0||*std::max_element(ind.begin(),ind.end())>=nnz)
    throw std::invalid_argument("source undefined zero-edge launch or feature-index beyond e-sized weight array");
  if(rows<=16&&cols<=16) {
    for(const auto& row:M){for(float a:row)std::cout<<a<<" ";std::cout<<std::endl;}
    std::cout<<"values = [ ";for(float a:val)std::cout<<int(a)<<" ";std::cout<<"]"<<std::endl;
    std::cout<<"row pointer = [ ";for(int a:ptr)std::cout<<a<<" ";std::cout<<"]"<<std::endl;
    std::cout<<"col indices = [ ";for(int a:ind)std::cout<<a<<" ";std::cout<<"]"<<std::endl;
  }
  const char* root=std::getenv("JACCARD_CAPTURE");std::string dir;
  if(root) {
    dir=std::string(root)+"/"+std::to_string(rows)+"_"+std::to_string(cols);
#ifdef DEBUG
    dir+="_debug";
#endif
    std::vector<float> dense;dense.reserve(size_t(rows)*cols);
    for(const auto& row:M)dense.insert(dense.end(),row.begin(),row.end());
    save_field(dir.c_str(),"dense.f32",dense.data(),dense.size()*4);
    save_field(dir.c_str(),"csr_ptr.i32",ptr.data(),ptr.size()*4);
    save_field(dir.c_str(),"csr_ind.i32",ind.data(),ind.size()*4);
    save_field(dir.c_str(),"csr_val.f32",val.data(),val.size()*4);
  }
  Graph g{rows,nnz,ptr.data(),ind.data(),val.data()};
  run_mode(g,iteration,true,root?dir.c_str():nullptr);
  run_mode(g,iteration,false,root?dir.c_str():nullptr);
  return 0;
}
int main(int argc,char**argv) {
  try{return driver(argc,argv);}
  catch(const std::exception&e){std::fprintf(stderr,"ERROR: %s\n",e.what());return 2;}
}
