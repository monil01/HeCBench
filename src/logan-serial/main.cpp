#include "logan.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

struct Alignment { std::string q,t,strand; int v,h; };
struct Segments { std::string lq,lt,rq,rt; };
static char complement(char c) {
  switch(c) { case 'A':return 'T'; case 'T':return 'A';
    case 'C':return 'G'; case 'G':return 'C'; }
  throw std::runtime_error("invalid complemented nucleotide");
}
int main(int argc, char **argv) {
  try {
    if (argc!=5) throw std::runtime_error("usage: main input ksize xdrop ngpus");
    int k=std::stoi(argv[2]), drop=std::stoi(argv[3]), groups=std::stoi(argv[4]);
    if(k<=0 || drop<0 || groups<1 || groups>8) throw std::runtime_error("invalid parameters");
    std::ifstream input(argv[1]);
    if(!input) throw std::runtime_error("cannot open input file");
    // The source counts newline-terminated records, ignoring a final partial line.
    size_t count=std::count(std::istreambuf_iterator<char>(input),
                            std::istreambuf_iterator<char>(), '\n');
    input.clear(); input.seekg(0);
    std::vector<Alignment> alignments(count);
    for(auto &a:alignments) {
      std::string line, v,h; std::getline(input,line); std::istringstream s(line);
      if(!std::getline(s,a.q,'\t') || !std::getline(s,v,'\t') ||
         !std::getline(s,a.t,'\t') || !std::getline(s,h,'\t') ||
         !std::getline(s,a.strand,'\t')) throw std::runtime_error("invalid input record");
      a.v=std::stoi(v); a.h=std::stoi(h);
    }
    input.close();
    const auto start=std::chrono::steady_clock::now();
    std::vector<Seed> seeds; seeds.reserve(count);
    for(auto &a:alignments) {
      // Preserve source behavior: complement only, without reversing the string.
      if(a.strand=="c") {
        std::transform(a.t.begin(),a.t.end(),a.t.begin(),complement);
        a.h=int(a.t.size())-a.h-k;
      }
      if(a.h<0 || a.v<0 || size_t(a.h)+k>a.t.size() || size_t(a.v)+k>a.q.size())
        throw std::runtime_error("seed lies outside sequence");
      seeds.emplace_back(a.h,a.v,k);
    }
    const size_t batch=30000*groups;
    for(size_t first=0; first<count; first+=batch) {
      size_t n=std::min(batch,count-first);
      std::vector<Segments> segments(n);
      std::vector<Seed> right(seeds.begin()+first,seeds.begin()+first+n);
      std::vector<int> leftScore(n), rightScore(n);
      for(size_t j=0;j<n;++j) {
        const auto &a=alignments[first+j]; const auto &seed=seeds[first+j];
        auto &s=segments[j];
        s.lq=a.q.substr(0,seed.beginV); std::reverse(s.lq.begin(),s.lq.end());
        s.lt=a.t.substr(0,seed.beginH);
        s.rq=a.q.substr(seed.endV); s.rt=a.t.substr(seed.endH);
        std::reverse(s.rt.begin(),s.rt.end());
      }
      const auto begin=std::chrono::steady_clock::now();
      for(size_t j=0;j<n;++j) {
        const auto &s=segments[j];
        leftScore[j]=extend(s.lq,s.lt,drop,seeds[first+j],true);
        rightScore[j]=extend(s.rq,s.rt,drop,right[j],false);
      }
      const auto end=std::chrono::steady_clock::now();
      std::cout<<"CPU only time [seconds]:\t"<<std::chrono::duration<double>(end-begin).count()<<std::endl;
      for(size_t j=0;j<n;++j) {
        seeds[first+j].endH=right[j].endH; seeds[first+j].endV=right[j].endV;
        std::cout<<leftScore[j]+rightScore[j]+k<<std::endl;
      }
    }
    std::cout<<"Total execution time [seconds]:\t"
             <<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
    return 0;
  } catch(const std::exception &e) { std::cerr<<"Error: "<<e.what()<<'\n'; return 1; }
}
