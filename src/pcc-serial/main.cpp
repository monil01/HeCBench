// Pearson correlation host translation; source copyright in COPYRIGHT.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

static void normalize(std::vector<float>& data, int n, int l) {
  for(int i=0;i<n;++i) {
    float* row=data.data()+static_cast<size_t>(i)*l;
    double mean=0,norm=0;
    for(int t=0;t<l;++t)mean+=row[t];
    mean/=l;
    for(int t=0;t<l;++t)norm+=(row[t]-mean)*(row[t]-mean);
    norm=std::sqrt(norm);
    for(int t=0;t<l;++t)row[t]=norm ? static_cast<float>((row[t]-mean)/norm) : 0.f;
  }
}

static float dot(const float* a,const float* b,int l) {
  float sum=0;
  for(int t=0;t<l;++t)sum+=a[t]*b[t];
  return sum;
}

// Independent centered covariance and norms from raw, unnormalized input.
static long double oracle(const float* a,const float* b,int l) {
  long double ma=0,mb=0,aa=0,bb=0,ab=0;
  for(int t=l;t-->0;){ma+=a[t];mb+=b[t];}
  ma/=l;mb/=l;
  for(int t=l;t-->0;){long double x=a[t]-ma,y=b[t]-mb;aa+=x*x;bb+=y*y;ab+=x*y;}
  return aa==0 || bb==0 ? 0 : ab/std::sqrt(aa*bb);
}

static bool checks() {
  std::vector<float> raw={1,2,3,4,4,3,2,1,5,5,5,5,2,4,6,8},data=raw;
  normalize(data,4,4);
  for(int i=0;i<4;++i)for(int j=i+1;j<4;++j) {
    const float got=dot(data.data()+i*4,data.data()+j*4,4);
    if(std::fabs(got-oracle(raw.data()+i*4,raw.data()+j*4,4))>1e-6)return false;
  }
  std::default_random_engine gen(123);std::uniform_real_distribution<float> random(-6.f,6.f);
  for(int n:{1,2,7,31})for(int l:{1,2,17,165}) {
    raw.resize(n*l);for(float&x:raw)x=random(gen);data=raw;normalize(data,n,l);
    for(int i=0;i<n;++i)for(int j=i+1;j<n;++j)
      if(std::fabs(dot(data.data()+i*l,data.data()+j*l,l)-oracle(raw.data()+i*l,raw.data()+j*l,l))>1e-5)return false;
  }
  return true;
}

static int parse(const char* s) {
  errno=0;char*end;const long n=std::strtol(s,&end,10);
  if(errno || end==s || *end || n<1 || n>2147483647L)throw std::runtime_error("positive integer required");
  return static_cast<int>(n);
}

int main(int argc,char**argv) {
  if(argc==2 && std::strcmp(argv[1],"--check")==0) {const bool ok=checks();std::puts(ok?"Independent correlation checks PASS":"FAIL");return ok?0:1;}
  if(argc!=3){std::cout<<"Usage: "<<argv[0]<<" <Number of voxels> <Length of time series>\n";return 1;}
  try {
    const int n=parse(argv[1]),l=parse(argv[2]);
    std::cout<<"Number of voxels: "<<n<<"  Length of time series: "<<l<<"\n\n";
    std::vector<float> data(static_cast<size_t>(n)*l),row(n);
    std::default_random_engine gen(123);std::uniform_real_distribution<float> random(-6.f,6.f);
    for(float&x:data)x=random(gen);
    std::vector<float> raw;
    if(n<=100)raw=data;
    std::cout<<"\nComputing correlations ...\n";std::cout.flush();
    auto begin=std::chrono::steady_clock::now();normalize(data,n,l);
    double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
    double checksum=0;bool ok=true;
    const bool file=n<100 && l<100;
    std::ofstream output;if(file){output.open("corrs.txt");if(!output)throw std::runtime_error("cannot write corrs.txt");}
    for(int i=0;i<n;++i) {
      begin=std::chrono::steady_clock::now();
      for(int j=i+1;j<n;++j)row[j]=dot(data.data()+static_cast<size_t>(i)*l,data.data()+static_cast<size_t>(j)*l,l);
      seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
      for(int j=i+1;j<n;++j) {
        if(!std::isfinite(row[j]))ok=false;
        checksum+=row[j];
        if(file)output<<row[j]<<'\n';
        if(!raw.empty() && std::fabs(row[j]-oracle(raw.data()+i*l,raw.data()+j*l,l))>1e-5)ok=false;
      }
    }
    std::cout<<"\nRunning time for computing correlations: \n"<<seconds<<" (s)\nChecksum: "<<checksum<<"\n";
    if(file)std::cout<<"\nWriting correlation values into the text file ... \n\nCorrelations are stored into the text file corrs.txt \n";
    if(!ok){std::cerr<<"Correlation verification FAILED\n";return 1;}
    return 0;
  }catch(const std::exception&e){std::cerr<<"pcc: "<<e.what()<<'\n';return 1;}
}
