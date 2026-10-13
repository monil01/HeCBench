// Independent dense Boolean product oracle: does not use port helpers or RNG.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cmath>
struct Factor {int rows,dim; std::vector<unsigned char> x;};
static Factor read(const char* name) {
  std::ifstream f(name); Factor a{}; size_t declared;
  if(!(f>>a.rows>>a.dim>>declared)||a.rows<1||a.dim<1||a.dim>32)
    throw std::runtime_error("bad factor header");
  size_t actual=0;
  for(int i=0;i<a.rows;++i) {
    std::string line; if(!(f>>line)||line.size()!=size_t(a.dim)) throw std::runtime_error("bad factor row");
    for(char b:line) {if(b!='0'&&b!='1') throw std::runtime_error("bad factor bit"); a.x.push_back(b-'0'); actual+=b=='1';}
  }
  std::string extra; if(actual!=declared || f>>extra) throw std::runtime_error("bad factor count");
  return a;
}
int main(int argc,char** argv) {
  try {
    if(argc!=5) throw std::runtime_error("usage: accuracy input factor_A factor_B distances");
    Factor A=read(argv[2]),B=read(argv[3]); int h,w; size_t nnz;
    std::ifstream f(argv[1]); if(!(f>>h>>w>>nnz)||h!=A.rows||w!=B.rows||A.dim!=B.dim) throw std::runtime_error("dimensions differ");
    std::vector<unsigned char> truth(size_t(h)*w,0);
    for(size_t z=0;z<nnz;++z) {int i,j; if(!(f>>i>>j)||i<0||i>=h||j<0||j>=w) throw std::runtime_error("bad coordinate"); truth[size_t(i)*w+j]=1;}
    uint64_t tp=0,tn=0,fp=0,fn=0;
    for(int i=0;i<h;++i) for(int j=0;j<w;++j) {
      bool p=false;
      for(int k=0;k<A.dim;++k) if(A.x[size_t(i)*A.dim+k] && B.x[size_t(j)*B.dim+k]) {p=true; break;}
      bool t=truth[size_t(i)*w+j]; tp+=p&&t; tn+=!p&&!t; fp+=p&&!t; fn+=!p&&t;
    }
    std::ifstream d(argv[4]); double v,best=2; size_t count=0;
    while(d>>v) {if(!std::isfinite(v)||v<0||v>1) throw std::runtime_error("bad distance"); best=std::min(best,v); ++count;}
    if(!count || !d.eof()) throw std::runtime_error("bad distances file");
    double expected=double(fp+fn)/h/w;
    // Six-digit source output rounding is bounded by the mandated default tolerance.
    if(std::abs(best-expected)>1e-3*std::max(1.0,std::abs(expected))) throw std::runtime_error("FAIL: independent distance mismatch");
    std::cout<<"PASS dense latent-OR oracle: dimensions="<<h<<'x'<<w<<" runs="<<count
      <<" TP="<<tp<<" TN="<<tn<<" FP="<<fp<<" FN="<<fn<<" error="<<fp+fn
      <<" relative="<<expected<<" recorded_best="<<best<<" absolute_difference="<<std::abs(best-expected)<<'\n';
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
