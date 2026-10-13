// Independent coordinate-matrix oracle: stores every DP cell, and evaluates
// predecessor paths by (row,column), rather than rotating packed antidiagonals.
#include "logan.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

struct Oracle { int score, col, row, lower, upper; };
static Oracle matrix(std::string q, std::string t, int drop) {
  std::reverse(t.begin(),t.end());
  int nq=int(q.size()), nt=int(t.size());
  if(!nq || !nt) return {0,0,0,0,0};
  const int U=-32767;
  // Halo permits the source's boundary guards outside the physical matrix.
  std::vector<std::vector<int>> cells(nt+3,std::vector<int>(nq+3,U));
  auto get=[&](int d,int c) {
    int r=d-c;
    return r<0 || r>=nt+3 || c<0 || c>=nq+3 ? U : cells[r][c];
  };
  auto put=[&](int d,int c,int value) { cells.at(d-c).at(c)=value; };
  put(0,0,0); put(1,0,-1); put(1,1,-1);
  int begin=1,end=2,peak=0,d=1,lower=0,upper=0;
  std::vector<int> starts(nq+nt+5),ends(nq+nt+5);
  starts[0]=0;ends[0]=1; starts[1]=0;ends[1]=2;
  while(begin<end) {
    ++d; starts[d]=begin-1; ends[d]=end+1;
    // Global-alignment axis penalties are admitted with strict drop cutoff.
    for(int c=begin-1;c<=end;++c) {
      int r=d-c;
      if(c==0 || r==0) {
        if(-d>peak-drop) put(d,c,int16_t(-d));
      } else if(c>=begin && c<end) {
        int paths[3]={get(d-1,c)-1,get(d-1,c-1)-1,
          get(d-2,c-1)+(q[c-1]==t[r-1] ? 1 : -1)};
        int optimum=*std::max_element(paths,paths+3);
        if(optimum>=peak-drop) put(d,c,int16_t(optimum));
      }
    }
    for(int c=starts[d];c<ends[d];++c) peak=std::max(peak,get(d,c));
    // A boundary survives if either of the two supporting wavefronts lives.
    int first=end+1,last=begin-2;
    for(int c=begin;c<=end;++c) {
      if(get(d,c)!=U || get(d-1,c-1)!=U) first=std::min(first,c);
    }
    // The right boundary uses same-column predecessors.
    for(int c=begin-1;c<end;++c) {
      if(get(d,c)!=U || get(d-1,c)!=U) last=std::max(last,c);
    }
    // If every cell is dead, CUDA's right scan reaches the leading guard.
    begin=std::min(first,end+1);
    end=std::max(last+2,starts[d]+1);
    lower=std::min(lower,2*begin-d);
    upper=std::max(upper,2*end-4-d);
    begin=std::max(begin,d+1-nt); end=std::min(end,nq+1);
  }
  int col=ends[d]-2,row=d-col,value=get(d,col);
  if(value==U) {
    int prev=ends[d-1]-2;
    if(get(d-1,prev)!=U) { col=prev;row=d-1-col;value=get(d-1,col); }
    else if(ends[d-1]-starts[d-1]>2 && get(d-1,prev-1)!=U) {
      col=prev-1;row=d-1-col;value=get(d-1,col);
    }
  }
  if(value==U) {
    for(int c=starts[d-2];c<ends[d-2];++c) if(get(d-2,c)>value) {
      value=get(d-2,c);col=c;row=d-2-c;
    }
  }
  return {value,col,row,lower,upper};
}
static uint64_t checks=0;
static void check(const std::string &q,const std::string &t,int drop) {
  auto ref=matrix(q,t,drop);
  for(bool left:{false,true}) {
    Seed seed(100,100,17);
    int actual=extend(q,t,drop,seed,left);
    int h=left ? seed.beginH : seed.endH;
    int v=left ? seed.beginV : seed.endV;
    int expectedH=left ? 100-ref.row : 117+ref.row;
    int expectedV=left ? 100-ref.col : 117+ref.col;
    int expectedLower=std::min(0,left ? ref.lower : -ref.upper);
    int expectedUpper=std::max(0,left ? ref.upper : -ref.lower);
    if(actual!=ref.score || h!=expectedH || v!=expectedV ||
       seed.lower!=expectedLower || seed.upper!=expectedUpper) {
      std::ostringstream msg; msg<<"mismatch q="<<q<<" t="<<t<<" drop="<<drop
        <<" actual="<<actual<<" expected="<<ref.score<<" H="<<h<<"/"<<expectedH
        <<" V="<<v<<"/"<<expectedV<<" lower="<<seed.lower<<"/"<<expectedLower
        <<" upper="<<seed.upper<<"/"<<expectedUpper;
      throw std::runtime_error(msg.str());
    }
    ++checks;
  }
}
static std::string dna(unsigned value,int n) {
  std::string s(n,'A');for(char &c:s) {c="ACGT"[value%4];value/=4;}return s;
}
int main(int argc,char **argv) {
  try {
    // Closed-form ungapped perfect-match and mismatch checks, independent
    // even of the matrix oracle's frontier policy.
    for(int n=1;n<=200;++n) {
      Seed s(300,300,17);
      if(extend(std::string(n,'A'),std::string(n,'A'),1000,s,false)!=n)
        throw std::runtime_error("perfect match analytic failure");
      Seed m(300,300,17);
      if(extend(std::string(n,'A'),std::string(n,'C'),1000,m,false)!=-n)
        throw std::runtime_error("mismatch analytic failure");
    }
    for(int n=0;n<=3;++n) for(int m=0;m<=3;++m)
      for(unsigned a=0;a<(1u<<(2*n));++a) for(unsigned b=0;b<(1u<<(2*m));++b)
        for(int drop:{0,1,2,3,21,100}) check(dna(a,n),dna(b,m),drop);
    std::mt19937 rng(12345);
    for(int i=0;i<2000;++i) {
      std::string q(rng()%80,'A'),t(rng()%80,'A');
      for(char &c:q)c="ACGT"[rng()%4];
      for(char &c:t)c="ACGT"[rng()%4];
      check(q,t,int(rng()%30));
    }
    // Independent parsing and strand preprocessing on real source records.
    if(argc>1) {
      std::ifstream in(argv[1]); if(!in) throw std::runtime_error("missing accuracy dataset");
      int limit=argc>2 ? std::stoi(argv[2]) : 100;
      int realDrop=argc>3 ? std::stoi(argv[3]) : 100;
      std::string line;int n=0;
      while(n<limit && std::getline(in,line)) {
        std::istringstream ss(line);std::string q,t,strand;int v,h;
        if(!(ss>>q>>v>>t>>h>>strand))throw std::runtime_error("invalid accuracy record");
        if(strand=="c") {
          for(char &c:t) { auto i=std::string("ACGT").find(c);c=std::string("TGCA").at(i); }
          h=int(t.size())-h-17;
        }
        std::string lq=q.substr(0,v),lt=t.substr(0,h);
        std::reverse(lq.begin(),lq.end());
        std::string rq=q.substr(v+17),rt=t.substr(h+17);
        std::reverse(rt.begin(),rt.end());
        check(lq,lt,realDrop);check(rq,rt,realDrop);
        int expected=17+matrix(lq,lt,realDrop).score+matrix(rq,rt,realDrop).score;
        std::cout<<"record "<<n<<" expected score "<<expected<<'\n';
        ++n;
      }
      std::cout<<"Source dataset records checked: "<<n<<'\n';
    }
    std::cout<<"PASS exact scores, endpoints and diagonal bounds: "<<checks<<" direction cases; 400 analytic cases\n";
  } catch(const std::exception &e) {std::cerr<<"FAIL "<<e.what()<<'\n';return 1;}
}
