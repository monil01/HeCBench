// Serial translation of cuBool's uint32 CUDA path. See LICENSE and README.md.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using std::vector;
using std::string;
struct RNG { uint32_t x, y, z, w, c; };
static uint32_t hash32(uint32_t x) {
  x = (x + 0x7ed55d16u) + (x << 12);
  x = (x ^ 0xc761c23cu) ^ (x >> 19);
  x = (x + 0x165667b1u) + (x << 5);
  x = (x + 0xd3a2646cu) ^ (x << 9);
  x = (x + 0xfd7046c5u) + (x << 3);
  return (x ^ 0xb55a4f09u) ^ (x >> 16);
}
static RNG initial(uint32_t seed) {
  RNG s{}; s.w = seed ? seed : UINT32_MAX;
  for (int i=0; i<8; ++i) {
    s.x=hash32(s.w); s.y=hash32(s.x); s.z=hash32(s.y); s.w=hash32(s.z);
  }
  return s;
}
static uint32_t random32(RNG& s) {
  s.y ^= s.y << 5; s.y ^= s.y >> 7; s.y ^= s.y << 22;
  uint32_t t=s.z+s.w+s.c;
  s.z=s.w; s.c=t>>31; s.w=t&2147483647u; s.x+=1411392427u;
  return s.x+s.y+s.w;
}
struct Config {
  size_t verbosity=1, maxIterations=0, show=SIZE_MAX, move=SIZE_MAX, stuck=SIZE_MAX;
  uint32_t lines=0, seed=0, depth=2;
  int dim=20, weight=1;
  float threshold=std::numeric_limits<float>::lowest(), ts=0, te=-1, factor=.98f, chance=.1f;
};
static uint32_t mask(int dim) { return UINT32_MAX >> (32-dim); }
static uint32_t flip(int dim, RNG s, const Config& c) {
  float r=random32(s)/float(UINT32_MAX);
  if(r<c.chance) {
    uint32_t m=mask(dim);
    for(uint32_t d=0; d<c.depth; ++d) m &= random32(s);
    return m;
  }
  return uint32_t(1) << (random32(s)%dim);
}
static bool accept(RNG s, float error, float temperature, int length) {
  if(error<=0) return true;
  if(temperature<=0) return false;
  float r=random32(s)/float(UINT32_MAX);
  return r < std::exp(-error/length/temperature);
}
struct Matrix {
  int h=0,w=0; float density=0; vector<uint32_t> bits;
  int at(int i,int j) const { return (bits[size_t(i/32)*w+j]>>(i%32))&1; }
  void set(int i,int j) { bits[size_t(i/32)*w+j] |= uint32_t(1)<<(i%32); }
};
static Matrix input(const string& name,int dim) {
  Matrix C; uint64_t ones=0;
  const string separator(73,'-');
  std::cout<<separator<<'\n';
  if(name=="test") {
    C.h=C.w=5000; C.bits.assign(size_t((C.h+31)/32)*C.w,0);
    vector<uint32_t> A(C.h,mask(dim)), B(C.w,mask(dim)); RNG s=initial(42);
    for(auto& a:A) for(int d=0;d<4;++d) a &= random32(s);
    for(auto& b:B) for(int d=0;d<4;++d) b &= random32(s);
    for(int j=0;j<C.w;++j) for(int i=0;i<C.h;++i) if(A[i]&B[j]) {C.set(i,j); ++ones;}
    std::cout<<"MATRIX CREATION COMPLETE\nHeight: "<<C.h<<"\nWidth: "<<C.w;
  } else {
    std::ifstream f(name);
    if(!(f>>C.h>>C.w>>ones) || C.h<=0 || C.w<=0 || C.h>INT32_MAX-31)
      throw std::runtime_error("Invalid or unavailable dataset: "+name);
    if(ones>uint64_t(C.h)*C.w) throw std::runtime_error("Invalid nonzero count");
    C.bits.assign(size_t((C.h+31)/32)*C.w,0);
    for(uint64_t n=0;n<ones;++n) {
      int64_t i,j;
      if(!(f>>i>>j) || i<0 || j<0 || i>=C.h || j>=C.w)
        throw std::runtime_error("Invalid or truncated dataset coordinates");
      C.set(int(i),int(j));
    }
    string extra; if(f>>extra) throw std::runtime_error("Unexpected trailing dataset entries");
    std::cout<<"READING OF DATA FILE COMPLETE\nRead height: "<<C.h<<"\nRead width: "<<C.w;
  }
  C.density=float(ones)/C.h/C.w;
  std::cout<<"\nNon-zero elements: "<<ones<<"\nDensity: "<<std::fixed<<std::setprecision(6)<<C.density
           <<std::defaultfloat<<"\n"<<separator<<'\n';
  return C;
}
static vector<uint32_t> initialize(int n,int dim,uint32_t seed,float threshold) {
  vector<uint32_t> a(n,0);
  // Avoid the source's undefined conversion of infinity when density is zero.
  if(threshold<=0) return a;
  int depth=int(-std::log2(threshold)+1);
  if(depth<16) for(int i=0;i<n;++i) {
    RNG s=initial(seed+uint32_t(i)); a[i]=mask(dim);
    for(int d=0;d<depth;++d) a[i] &= random32(s);
  }
  return a;
}
static float measure(int product,int truth,float weight) {
  return truth ? weight*(product^truth) : float(product^truth);
}
static float distance(const Matrix& C,const vector<uint32_t>& A,const vector<uint32_t>& B,float weight) {
  // Accumulate per row: source error_t is float. Padding contributes zero.
  float total=0;
  for(int i=0;i<C.h;++i) {
    float row=0;
    for(int j=0;j<C.w;++j) row+=measure(bool(A[i]&B[j]),C.at(i,j),weight);
    total+=row;
  }
  return total;
}
static float update(const Matrix& C,vector<uint32_t>& A,const vector<uint32_t>& B,
                    bool transpose,uint32_t start,uint32_t lines,uint32_t seed,
                    float temperature,float weight,const Config& c) {
  int n=transpose?C.w:C.h, other=transpose?C.h:C.w;
  uint64_t padded=(uint64_t(n)+15)/16*16;
  uint64_t count=(uint64_t(std::min(lines,uint32_t(n)))+15)/16*16;
  float delta=0;
  for(uint64_t id=0;id<count;++id) {
    int i=int((start+id)%padded); if(i>=n) continue;
    RNG s=initial(seed+uint32_t(id)); uint32_t proposed=A[i]^flip(c.dim,s,c);
    float error=0;
    for(int j=0;j<other;++j) {
      int truth=transpose?C.at(j,i):C.at(i,j);
      error+=measure(bool(proposed&B[j]),truth,weight)-measure(bool(A[i]&B[j]),truth,weight);
    }
    if(accept(s,error,temperature,other)) { A[i]=proposed; delta+=error; }
  }
  return delta;
}
struct Result { vector<uint32_t> A,B; float error=std::numeric_limits<float>::max(); vector<float> distances; };
static Result factorize(const Matrix& C,size_t runs,const Config& c) {
  Result best; RNG seeds=initial(c.seed);
  float chance=float(::sqrt(1-::pow(1-C.density,float(1)/c.dim)));
  for(size_t run=0;run<runs;++run) {
    uint32_t initSeed=random32(seeds), runSeed=random32(seeds);
    std::cout<<"Starting run "<<run<<" in slot 0 with seed "<<runSeed<<"\n";
    auto A=initialize(C.h,c.dim,initSeed,chance);
    auto B=initialize(C.w,c.dim,initSeed+uint32_t(C.h),chance);
    float current=distance(C,A,B,float(c.weight)), host=current, prev=host;
    float temp=c.ts, weight=float(c.weight); size_t iteration=0, stuck=0;
    if(c.verbosity) std::cout<<"\tStart distance for slot 0\tabs_err: "<<host<<"\trel_err: "<<host/C.h/C.w<<"\n";
    RNG s=initial(runSeed);
    uint32_t lines=uint32_t(std::min<uint64_t>((uint64_t(c.lines)+15)/16*16,UINT32_MAX));
    while(host>c.threshold && iteration++<c.maxIterations && temp>c.te && stuck<c.stuck) {
      uint32_t start=(random32(s)%C.h)/16*16, seed=random32(s)+uint32_t(iteration);
      current+=update(C,A,B,false,start,lines,seed,temp/10,weight,c);
      start=(random32(s)%C.w)/16*16; seed=random32(s)+uint32_t(iteration);
      current+=update(C,B,A,true,start,lines,seed,temp/10,weight,c);
      if(iteration%100==0) {
        host=current; stuck=host==prev?stuck+100:0; prev=host;
      }
      if(c.verbosity>1 && iteration%c.show==0)
        std::cout<<"Iteration: "<<iteration<<"\tabs_err: "<<host<<"\trel_err: "<<host/C.h/C.w<<"\ttemp: "<<temp<<"\n";
      if(iteration%c.move==0) {
        temp*=c.factor; if(weight>1) weight*=c.factor; if(weight<1) weight=1;
      }
    }
    if(c.verbosity) {
      std::cout<<"\tBreak condition for slot 0:\t";
      if(!(iteration<c.maxIterations)) std::cout<<"Reached iteration limit: "<<c.maxIterations;
      if(!(host>c.threshold)) std::cout<<"Distance below threshold: "<<c.threshold;
      if(!(temp>c.te)) std::cout<<"Temperature below threshold";
      if(!(stuck<c.stuck)) std::cout<<"Stuck for "<<stuck<<" iterations";
      std::cout<<" after "<<iteration<<" iterations.\n";
    }
    float final=distance(C,A,B,1); best.distances.push_back(final/C.h/C.w);
    if(c.verbosity) std::cout<<"\tFinal distance for slot 0\tabs_err: "<<final<<"\trel_err: "<<final/C.h/C.w<<"\n";
    if(final<best.error) {
      best.error=final; best.A=A; best.B=B;
      if(c.verbosity) std::cout<<"\tResult is better than previous best. Copying to host.\n";
    }
  }
  return best;
}
static int popcount(uint32_t x) {int n=0; while(x) {n+=x&1; x>>=1;} return n;}
static void output(const string& name,const Result& r,int dim) {
  std::time_t now=std::time(nullptr); std::tm t=*std::localtime(&now);
  string date=std::to_string(t.tm_mon+1)+"-"+std::to_string(t.tm_mday)+"_"+std::to_string(t.tm_hour)+":"+std::to_string(t.tm_min)+":"+std::to_string(t.tm_sec);
  string fn=name+"_distances_"+date+".txt"; std::ofstream d(fn);
  if(!d) throw std::runtime_error("Cannot write "+fn);
  for(size_t i=0;i<r.distances.size();++i) {if(i) d<<'\n'; d<<r.distances[i];}
  d.close(); if(!d) throw std::runtime_error("Write failed: "+fn);
  std::cout<<"Writing to files \""<<fn<<"\" complete\n";
  string filenames[2];
  for(int which=0;which<2;++which) {
    const auto& a=which?r.B:r.A;
    fn=name+"_best_factor_"+(which?"B_":"A_")+date+".data";
    filenames[which]=fn;
    std::ofstream f(fn); if(!f) throw std::runtime_error("Cannot write "+fn);
    size_t ones=0; for(auto x:a) ones+=popcount(x);
    f<<a.size()<<' '<<dim<<' '<<ones<<'\n';
    for(auto x:a) {for(int k=0;k<dim;++k) f<<((x>>k)&1); f<<'\n';}
    f.close(); if(!f) throw std::runtime_error("Write failed: "+fn);
  }
  std::cout<<"Writing to files \""<<filenames[0]<<"\" and \""<<filenames[1]<<"\" complete\n";
}
static void report(const Matrix& C,const Result& r,int dim) {
  uint64_t tp=0,tn=0,fp=0,fn=0;
  for(int j=0;j<C.w;++j) for(int i=0;i<C.h;++i) {
    bool p=(r.A[i]&r.B[j])!=0, truth=C.at(i,j);
    tp+=truth&&p; tn+=!truth&&!p; fp+=!truth&&p; fn+=truth&&!p;
  }
  if(std::abs(double(r.error)-double(fp+fn))>=1e-3)
    throw std::runtime_error("FAIL: final distance does not match confusion counts (absolute tolerance 1e-3)");
  std::cout<<"true_positives: \t"<<tp<<"\ttrue_negatives: \t"<<tn<<"\n"
           <<"false_positives:\t"<<fp<<"\tfalse_negatives:\t"<<fn<<"\n"
           <<"total error:\t"<<fp+fn<<"\trel error:\t"<<float(fp+fn)/(tp+tn+fp+fn)<<"\n"
           <<"precision:\t"<<float(tp)/(tp+fp)*100<<" %\n"
           <<"recall:   \t"<<float(tp)/(tp+fn)*100<<" %\n"
           <<"F1 score: \t"<<2.0f*tp/(2*tp+fp+fn)<<"\n";
  uint32_t a=0,b=0; for(auto x:r.A) a|=x; for(auto x:r.B) b|=x;
  std::cout<<"A uses "<<popcount(a)<<" of "<<dim<<" columns\nB uses "<<popcount(b)<<" of "<<dim<<" columns\n";
}
static uint64_t integer(const string& s) {
  size_t end; if(s.empty() || s[0]=='-') throw std::runtime_error("Expected nonnegative integer: "+s);
  uint64_t v=std::stoull(s,&end); if(end!=s.size()) throw std::runtime_error("Invalid integer: "+s); return v;
}
static float real(const string& s) {
  size_t end; float v=std::stof(s,&end);
  if(end!=s.size() || !std::isfinite(v)) throw std::runtime_error("Invalid finite real: "+s);
  return v;
}
static uint32_t u32(const string& s) {uint64_t v=integer(s); if(v>UINT32_MAX) throw std::runtime_error("Integer exceeds uint32"); return uint32_t(v);}
int main(int argc,char** argv) {
  try {
    if(argc<2) {
      std::cout<<"Usage: "<<argv[0]<<" dataset [-r runs] [-v verbosity] [-d dim] [-l lines] [-i iter] [-e err]\n"
        <<"  [--show s] [--ts start] [--te end] [-w|--weight weight] [--factor factor]\n"
        <<"  [--move move] [--seed seed] [--fc chance] [--fd depth] [--stuck s]\n";
      return 1;
    }
    string filename=argv[1]; Config c; size_t runs=1;
    for(int i=2;i<argc;i+=2) {
      string opt=argv[i]; if(i+1>=argc) throw std::runtime_error("Missing value for "+opt); string v=argv[i+1];
      if(opt=="-r") runs=integer(v); else if(opt=="-v") c.verbosity=integer(v);
      else if(opt=="-d") {uint64_t d=integer(v); if(d<1||d>32) throw std::runtime_error("dim must be 1..32"); c.dim=int(d);}
      else if(opt=="-l") c.lines=u32(v); else if(opt=="-i") c.maxIterations=integer(v);
      else if(opt=="-e") c.threshold=real(v); else if(opt=="--show") c.show=integer(v);
      else if(opt=="--ts") c.ts=real(v); else if(opt=="--te") c.te=real(v);
      else if(opt=="-w"||opt=="--weight") {
        size_t end; long long w=std::stoll(v,&end);
        if(end!=v.size() || w<INT32_MIN || w>INT32_MAX) throw std::runtime_error("Invalid int weight");
        c.weight=int(w);
      }
      else if(opt=="--factor") c.factor=real(v); else if(opt=="--move") c.move=integer(v);
      else if(opt=="--seed") c.seed=u32(v); else if(opt=="--fc") c.chance=real(v);
      else if(opt=="--fd") c.depth=u32(v); else if(opt=="--stuck") c.stuck=integer(v);
      else throw std::runtime_error("Unknown option: "+opt);
    }
    if(!runs || !c.show || !c.move || c.chance<0 || c.chance>1 || c.factor<0)
      throw std::runtime_error("Invalid run count, interval, probability, or reduction factor");
    std::cout<<"verbosity "<<c.verbosity<<"\nfactorDim "<<c.dim<<"\nmaxIterations "<<c.maxIterations
      <<"\nlinesAtOnce "<<c.lines<<"\ndistanceThreshold "<<c.threshold<<"\ndistanceShowEvery "<<c.show
      <<"\nstuckIterationsBeforeBreak "<<c.stuck<<"\ntempStart "<<c.ts<<"\ntempEnd "<<c.te
      <<"\nreduceFactor "<<c.factor<<"\nreduceStep "<<c.move<<"\nseed "<<c.seed
      <<"\nloadBalance 0\nflipManyChance "<<c.chance<<"\nflipManyDepth "<<c.depth<<"\nweight "<<c.weight<<"\n";
    Matrix C=input(filename,c.dim);
    std::cout<<"~~~ CPU cuBool ~~~\nMatrix dimensions:\t"<<C.h<<"x"<<C.w<<"\ncuBool initialization complete.\n";
    auto start=std::chrono::steady_clock::now(); Result r=factorize(C,runs,c);
    std::cout<<"# elapsed time (CPUKERNELLOOP): "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"s\n";
    output(filename,r,c.dim); report(C,r,c.dim);
    return 0;
  } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
