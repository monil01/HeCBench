// Independent cell-centred Gray-Scott equations, no production kernel imports.
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <stdexcept>
#include <cstring>

static float second(const std::vector<float> &v,unsigned id,unsigned coordinate,unsigned stride) {
  if(coordinate==0) return v[id+stride]-v[id];
  if(coordinate==127) return v[id-stride]-v[id];
  return (v[id+stride]-2.f*v[id])+v[id-stride];
}
int main(int argc,char **argv) {
  try {
    if(argc!=3) throw std::runtime_error("fullcheck <genuine initial state> <independent final state>");
    const unsigned n=128*128*128;
    std::vector<float> a(n),b(n),nextA(n),nextB(n);
    FILE *input=std::fopen(argv[1],"rb");
    if(!input) throw std::runtime_error("Cannot open input dump");
    bool good=std::fread(a.data(),sizeof(float),n,input)==n &&
      std::fread(b.data(),sizeof(float),n,input)==n && std::fgetc(input)==EOF;
    std::fclose(input);
    if(!good) throw std::runtime_error("Incomplete full input");
    const float da=.16f/(.5f*.5f),db=.08f/(.5f*.5f),c1=.0392f,c2=.0649f,dt=.25f;
    for(unsigned t=0;t<10000;++t) {
      for(unsigned id=0;id<n;++id) {
        unsigned x=id%128,y=(id/128)%128,z=id/(128*128);
        float ax=second(a,id,x,1),ay=second(a,id,y,128),az=second(a,id,z,128*128);
        float bx=second(b,id,x,1),by=second(b,id,y,128),bz=second(b,id,z,128*128);
        float lapA=da*((ax+ay)+az),lapB=db*((bx+by)+bz);
        float rate=(a[id]*b[id])*b[id];
        float ra=-rate+c1*(1.f-a[id]),rb=rate-(c1+c2)*b[id];
        nextA[id]=a[id]+(lapA+ra)*dt;
        nextB[id]=b[id]+(lapB+rb)*dt;
      }
      a.swap(nextA); b.swap(nextB);
      if((t+1)%1000==0) { std::printf("independent full equations timestep=%u/10000\n",t+1); std::fflush(stdout); }
    }
    for(unsigned i=0;i<n;++i) if(!std::isfinite(a[i]) || !std::isfinite(b[i]))
      throw std::runtime_error("Independent equation output nonfinite");
    FILE *output=std::fopen(argv[2],"wb");
    if(!output) throw std::runtime_error("Cannot open independent output");
    good=std::fwrite(a.data(),sizeof(float),n,output)==n &&
      std::fwrite(b.data(),sizeof(float),n,output)==n;
    if(std::fclose(output) || !good) throw std::runtime_error("Independent output write");
    float amin=100,bmin=100,amax=0,bmax=0;
    for(unsigned i=0;i<n;++i) { if(a[i]<amin) amin=a[i]; if(b[i]<bmin) bmin=b[i];
      if(a[i]>amax) amax=a[i]; if(b[i]>bmax) bmax=b[i]; }
    std::printf("full 10000 equation outputs=%u finite\nA %.9g %.9g B %.9g %.9g\n",2*n,amin,amax,bmin,bmax);
    return 0;
  } catch(const std::exception &e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}
