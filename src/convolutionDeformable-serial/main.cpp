// Serial DCNv2 forward and all backward stages. See README.md for contracts.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;
struct Shape {
  int n=100,c=64,o=64,h=128,w=128,kh=3,kw=3,sh=1,sw=1,ph=1,pw=1,dh=1,dw=1,g=2;
  int oh() const { return (h+2*ph-dh*(kh-1)-1)/sh+1; }
  int ow() const { return (w+2*pw-dw*(kw-1)-1)/sw+1; }
  int k() const { return kh*kw; }
  int p() const { return oh()*ow(); }
  int r() const { return c*k(); }
  int a() const { return 3*g*k(); }
  void validate() const {
    if(n<=0 || c<=0 || o<=0 || h<=0 || w<=0 || kh<=0 || kw<=0 || sh<=0 || sw<=0 ||
       dh<=0 || dw<=0 || ph<0 || pw<0 || g<=0 || c%g ||
       n>100 || c>256 || o>256 || h>512 || w>512 || kh>7 || kw>7 ||
       ph>512 || pw>512 || sh>512 || sw>512 || dh>16 || dw>16)
      throw std::runtime_error("invalid or excessive shape");
    if(oh()<=0 || ow()<=0 || oh()>512 || ow()>512 ||
       size_t(r())*p()>20000000 || size_t(a())*p()>20000000 ||
       size_t(n)*c*h*w>200000000 || size_t(n)*o*p()>200000000)
      throw std::runtime_error("invalid or excessive tensor size");
  }
};
struct Model { Vec x,w,b,pw,pb,target; };
struct Result { Vec y,dx,dw,db,doffset,dmask,dpw,dpb,offset,mask; double loss=0,ms=0,check_s=0; size_t checked=0; };

static float uniform(std::mt19937 &gen, float lo, float hi) {
  return float(gen() & 0xffffffU)*0x1p-24f*(hi-lo)+lo;
}
// ATen's contiguous CPU normal fill: blocks of 16, eight Box-Muller pairs.
// Scalar libm replaces its AVX polynomial approximations (checked by oracle).
static void normal16(float *x) {
  for(int j=0;j<8;++j) {
    float radius=std::sqrt(-2.0f*std::log(1.0f-x[j]));
    float theta=6.2831853071795864769f*x[j+8];
    x[j]=radius*std::cos(theta); x[j+8]=radius*std::sin(theta);
  }
}
static void normals(Vec &x, std::mt19937 &gen) {
  if(x.size()<16) throw std::runtime_error("seeded initialization requires at least 16 inputs");
  for(float &v:x) v=uniform(gen,0,1);
  for(size_t i=0;i+15<x.size();i+=16) normal16(x.data()+i);
  if(x.size()%16) {
    float *tail=x.data()+x.size()-16;
    for(int j=0;j<16;++j) tail[j]=uniform(gen,0,1);
    normal16(tail);
  }
}
// Philox4x32-10: key seed=0, counter's high 64 bits = CUDA thread subsequence.
static void philox(uint64_t subsequence,uint64_t counter,uint32_t out[4]) {
  uint32_t x=uint32_t(counter),y=uint32_t(counter>>32),z=uint32_t(subsequence),t=uint32_t(subsequence>>32);
  uint32_t k0=0,k1=0;
  for(int round=0;round<10;++round) {
    uint64_t a=uint64_t(0xd2511f53U)*x,b=uint64_t(0xcd9e8d57U)*z;
    uint32_t nx=uint32_t(b>>32)^y^k0,ny=uint32_t(b),nz=uint32_t(a>>32)^t^k1,nt=uint32_t(a);
    x=nx;y=ny;z=nz;t=nt;k0+=0x9e3779b9U;k1+=0xbb67ae85U;
  }
  out[0]=x;out[1]=y;out[2]=z;out[3]=t;
}
static void targets(Vec &target,size_t thread_cap) {
  size_t threads=std::min(thread_cap,((target.size()+255)/256)*256);
  for(size_t thread=0;thread<threads;++thread) {
    uint64_t counter=0;
    for(size_t base=thread;base<target.size();base+=4*threads,++counter) {
      uint32_t words[4];philox(thread,counter,words);
      for(int lane=0;lane<4;++lane) {
        size_t index=base+lane*threads;
        if(index<target.size()) {
          float u=float(words[lane])*0x1p-32f+0x1p-33f;
          float value=std::fma(u,0.02f,-0.01f);
          target[index]=value==0.01f ? -0.01f : value;
        }
      }
    }
  }
}
static Model initialize(const Shape &s,size_t thread_cap) {
  std::mt19937 gen(0);
  Model m;
  m.x.resize(size_t(s.n)*s.c*s.h*s.w);normals(m.x,gen);
  m.w.resize(size_t(s.o)*s.r());
  float bound=float(1.0/std::sqrt(double(s.r())));
  for(float &v:m.w) v=uniform(gen,-bound,bound);
  m.b.assign(s.o,0);
  // nn.Conv2d initialization consumes CPU RNG before init_offset zeroes it.
  for(size_t i=0;i<size_t(s.a())*s.r()+s.a();++i) (void)uniform(gen,-bound,bound);
  m.pw.assign(size_t(s.a())*s.r(),0);m.pb.assign(s.a(),0);
  m.target.resize(size_t(s.n)*s.o*s.p());targets(m.target,thread_cap);
  return m;
}
static float pixel(const float *x,const Shape &s,int y,int z) {
  return y>=0 && y<s.h && z>=0 && z<s.w ? x[y*s.w+z] : 0;
}
struct Sample { float v=0,dy=0,dx=0,weights[4]={0,0,0,0}; int iy=0,ix=0; bool valid=false; };
static Sample sample(const float *x,const Shape &s,float y,float z) {
  Sample t;
  if(y<=-1 || z<=-1 || y>=s.h || z>=s.w) return t;
  t.valid=true;t.iy=int(std::floor(y));t.ix=int(std::floor(z));
  float fy=y-t.iy,fx=z-t.ix;
  float v00=pixel(x,s,t.iy,t.ix),v01=pixel(x,s,t.iy,t.ix+1);
  float v10=pixel(x,s,t.iy+1,t.ix),v11=pixel(x,s,t.iy+1,t.ix+1);
  t.weights[0]=(1-fy)*(1-fx);t.weights[1]=(1-fy)*fx;
  t.weights[2]=fy*(1-fx);t.weights[3]=fy*fx;
  t.v=t.weights[0]*v00+t.weights[1]*v01+t.weights[2]*v10+t.weights[3]*v11;
  t.dy=-(1-fx)*v00-fx*v01+(1-fx)*v10+fx*v11;
  t.dx=-(1-fy)*v00+(1-fy)*v01-fy*v10+fy*v11;
  return t;
}
static void im2col(const Shape &s,const float *x,const Vec &off,const Vec &mask,Vec &col) {
  for(int c=0;c<s.c;++c) for(int k=0;k<s.k();++k) {
    int group=c/(s.c/s.g),oc=(group*s.k()+k)*2;
    for(int p=0;p<s.p();++p) {
      float y=(p/s.ow())*s.sh-s.ph+(k/s.kw)*s.dh+off[oc*s.p()+p];
      float z=(p%s.ow())*s.sw-s.pw+(k%s.kw)*s.dw+off[(oc+1)*s.p()+p];
      col[(c*s.k()+k)*s.p()+p]=sample(x+c*s.h*s.w,s,y,z).v*mask[(group*s.k()+k)*s.p()+p];
    }
  }
}
static Vec regular_columns(const Shape &s,const float *x) {
  Vec col(size_t(s.r())*s.p());
  for(int c=0;c<s.c;++c) for(int k=0;k<s.k();++k) for(int p=0;p<s.p();++p)
    col[(c*s.k()+k)*s.p()+p]=pixel(x+c*s.h*s.w,s,(p/s.ow())*s.sh-s.ph+(k/s.kw)*s.dh,
                                                    (p%s.ow())*s.sw-s.pw+(k%s.kw)*s.dw);
  return col;
}
static Vec convolution(const Shape &s,const Vec &col,const Vec &w,const Vec &b,int channels) {
  Vec y(size_t(channels)*s.p());
  for(int o=0;o<channels;++o) {
    float *row=y.data()+o*s.p();std::fill(row,row+s.p(),b[o]);
    for(int k=0;k<s.r();++k) {
      float weight=w[o*s.r()+k];if(weight==0) continue;
      const float *cr=col.data()+k*s.p();
      for(int p=0;p<s.p();++p) row[p]+=weight*cr[p];
    }
  }
  return y;
}
static void finite(const Vec &v,const char *name) {
  for(float x:v) if(!std::isfinite(x)) throw std::runtime_error(std::string("nonfinite ")+name);
}
static void close(float actual,double expected) {
  if(!std::isfinite(actual) || !std::isfinite(expected) ||
     std::abs(double(actual)-expected)>1e-3*std::max(1.0,std::abs(expected)))
    throw std::runtime_error("independent ordinary convolution sample mismatch");
}
// For the original zero-predictor model, use direct double dot products and
// gather gradients, independent of the production im2col and scatter paths.
static size_t standard_samples(const Shape &s,const Model &m,const float *x,const Vec &y,const Vec &dx,float upstream) {
  size_t count=0;
  for(size_t index=0;index<y.size();index+=65521) {
    int o=int(index/s.p()),p=int(index%s.p());double gold=m.b[o];
    for(int c=0;c<s.c;++c) for(int k=0;k<s.k();++k) {
      int yy=(p/s.ow())*s.sh-s.ph+(k/s.kw)*s.dh;
      int xx=(p%s.ow())*s.sw-s.pw+(k%s.kw)*s.dw;
      if(yy>=0 && yy<s.h && xx>=0 && xx<s.w)
        gold+=double(m.w[o*s.r()+c*s.k()+k])*x[(c*s.h+yy)*s.w+xx]*0.5;
    }
    close(y[index],gold);++count;
  }
  for(size_t index=0;index<dx.size();index+=65521) {
    int c=int(index/(s.h*s.w)),yy=int(index/s.w)%s.h,xx=int(index%s.w);double gold=0;
    for(int k=0;k<s.k();++k) {
      int py=yy+s.ph-(k/s.kw)*s.dh,px=xx+s.ph-(k%s.kw)*s.dw;
      if(py<0 || px<0 || py%s.sh || px%s.sw || py/s.sh>=s.oh() || px/s.sw>=s.ow()) continue;
      for(int o=0;o<s.o;++o) gold+=double(m.w[o*s.r()+c*s.k()+k])*upstream*0.5;
    }
    close(dx[index],gold);++count;
  }
  return count;
}
// Process one batch item at a time; dump retains all tensors only for oracle cases.
static Result evaluate(const Shape &s,const Model &m,bool retain) {
  Result res;
  res.dw.assign(m.w.size(),0);res.db.assign(s.o,0);
  res.dpw.assign(m.pw.size(),0);res.dpb.assign(s.a(),0);
  const float upstream=-1.0f/float(size_t(s.n)*s.o*s.p());
  bool predictor_zero=std::all_of(m.pw.begin(),m.pw.end(),[](float v){return v==0;});
  bool original_predictor=predictor_zero && std::all_of(m.pb.begin(),m.pb.end(),[](float v){return v==0;});
  for(int batch=0;batch<s.n;++batch) {
    const float *x=m.x.data()+size_t(batch)*s.c*s.h*s.w;
    Vec regular=regular_columns(s,x);
    Vec prediction=convolution(s,regular,m.pw,m.pb,s.a());
    Vec off(prediction.begin(),prediction.begin()+2*s.g*s.k()*s.p());
    Vec mask(size_t(s.g)*s.k()*s.p());
    for(size_t i=0;i<mask.size();++i) mask[i]=1.0f/(1.0f+std::exp(-prediction[off.size()+i]));
    Vec col(size_t(s.r())*s.p());im2col(s,x,off,mask,col);
    // CUDA computes the matrix product, then adds bias (not bias inside GEMM).
    Vec zero(s.o,0),y=convolution(s,col,m.w,zero,s.o);
    for(int o=0;o<s.o;++o) for(int p=0;p<s.p();++p) {
      y[o*s.p()+p]+=m.b[o];
      // Target/output subtraction is float32; mean reduction uses double here.
      res.loss+=float(m.target[(size_t(batch)*s.o+o)*s.p()+p]-y[o*s.p()+p]);
    }
    Vec dcol(col.size(),0);
    for(int k=0;k<s.r();++k) {
      float val=0;
      for(int o=0;o<s.o;++o) val+=m.w[o*s.r()+k]*upstream;
      std::fill(dcol.begin()+size_t(k)*s.p(),dcol.begin()+size_t(k+1)*s.p(),val);
    }
    Vec dx(size_t(s.c)*s.h*s.w,0),doff(off.size(),0),dmask(mask.size(),0);
    auto start=Clock::now();
    // Coordinate and mask gradients reduce over channels within each group.
    for(int g=0;g<s.g;++g) for(int k=0;k<s.k();++k) for(int p=0;p<s.p();++p) {
      int oc=2*(g*s.k()+k),mc=g*s.k()+k;
      float y0=(p/s.ow())*s.sh-s.ph+(k/s.kw)*s.dh+off[oc*s.p()+p];
      float x0=(p%s.ow())*s.sw-s.pw+(k%s.kw)*s.dw+off[(oc+1)*s.p()+p];
      float gy=0,gx=0,gm=0;
      for(int c=g*(s.c/s.g);c<(g+1)*(s.c/s.g);++c) {
        Sample t=sample(x+c*s.h*s.w,s,y0,x0);
        float top=dcol[(c*s.k()+k)*s.p()+p];
        gy+=t.dy*top*mask[mc*s.p()+p];gx+=t.dx*top*mask[mc*s.p()+p];gm+=top*t.v;
      }
      doff[oc*s.p()+p]=gy;doff[(oc+1)*s.p()+p]=gx;dmask[mc*s.p()+p]=gm;
    }
    // Serial scatter replaces CUDA atomicAdd. Traverse (channel,kernel,position).
    // The CUDA col2im wrapper passes pad_h for pad_w; retain that behavior.
    for(int c=0;c<s.c;++c) for(int k=0;k<s.k();++k) for(int p=0;p<s.p();++p) {
      int g=c/(s.c/s.g),oc=2*(g*s.k()+k);
      float y0=(p/s.ow())*s.sh-s.ph+(k/s.kw)*s.dh+off[oc*s.p()+p];
      float x0=(p%s.ow())*s.sw-s.ph+(k%s.kw)*s.dw+off[(oc+1)*s.p()+p];
      Sample t=sample(x+c*s.h*s.w,s,y0,x0);
      float top=dcol[(c*s.k()+k)*s.p()+p]*mask[(g*s.k()+k)*s.p()+p];
      if(t.valid) for(int i=0;i<4;++i) {
        int yy=t.iy+i/2,xx=t.ix+i%2;
        if(yy>=0 && yy<s.h && xx>=0 && xx<s.w)
          dx[(c*s.h+yy)*s.w+xx]+=t.weights[i]*top;
      }
    }
    im2col(s,x,off,mask,col);
    res.ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    // grad_output is constant for (target-output).mean(). Compute each float dot
    // once, then reuse across output channels, preserving the dot product order.
    for(int k=0;k<s.r();++k) {
      float val=0;for(int p=0;p<s.p();++p) val+=upstream*col[k*s.p()+p];
      for(int o=0;o<s.o;++o) res.dw[o*s.r()+k]+=val;
    }
    float biasgrad=0;for(int p=0;p<s.p();++p) biasgrad+=upstream;
    for(float &v:res.db) v+=biasgrad;
    Vec dpred(prediction.size());std::copy(doff.begin(),doff.end(),dpred.begin());
    for(size_t i=0;i<mask.size();++i) dpred[off.size()+i]=dmask[i]*mask[i]*(1-mask[i]);
    // Ordinary Conv2d backward through the learned offset/mask predictor.
    for(int a=0;a<s.a();++a) {
      const float *dp=dpred.data()+a*s.p();
      float val=0;for(int p=0;p<s.p();++p) val+=dp[p];res.dpb[a]+=val;
      for(int k=0;k<s.r();++k) {
        const float *rc=regular.data()+k*s.p();
        float sum=0;for(int p=0;p<s.p();++p) sum+=dp[p]*rc[p];
        res.dpw[a*s.r()+k]+=sum;
      }
    }
    if(!predictor_zero) {
      Vec dr(col.size(),0);
      for(int a=0;a<s.a();++a) for(int k=0;k<s.r();++k) {
        float weight=m.pw[a*s.r()+k];if(weight==0) continue;
        float *row=dr.data()+k*s.p();const float *dp=dpred.data()+a*s.p();
        for(int p=0;p<s.p();++p) row[p]+=weight*dp[p];
      }
      for(int c=0;c<s.c;++c) for(int k=0;k<s.k();++k) for(int p=0;p<s.p();++p) {
        int yy=(p/s.ow())*s.sh-s.ph+(k/s.kw)*s.dh;
        int xx=(p%s.ow())*s.sw-s.pw+(k%s.kw)*s.dw;
        if(yy>=0 && yy<s.h && xx>=0 && xx<s.w) dx[(c*s.h+yy)*s.w+xx]+=dr[(c*s.k()+k)*s.p()+p];
      }
    }
    auto checks_start=Clock::now();
    if(original_predictor) res.checked+=standard_samples(s,m,x,y,dx,upstream);
    finite(y,"output");finite(dx,"input gradient");finite(doff,"offset gradient");finite(dmask,"mask gradient");
    res.check_s+=std::chrono::duration<double>(Clock::now()-checks_start).count();
    if(retain) {
      res.y.insert(res.y.end(),y.begin(),y.end());res.dx.insert(res.dx.end(),dx.begin(),dx.end());
      res.doffset.insert(res.doffset.end(),doff.begin(),doff.end());res.dmask.insert(res.dmask.end(),dmask.begin(),dmask.end());
      res.offset.insert(res.offset.end(),off.begin(),off.end());res.mask.insert(res.mask.end(),mask.begin(),mask.end());
    }
  }
  res.loss/=double(size_t(s.n)*s.o*s.p());
  auto checks_start=Clock::now();
  finite(res.dw,"weight gradient");finite(res.db,"bias gradient");finite(res.dpw,"predictor weight gradient");finite(res.dpb,"predictor bias gradient");
  if(!std::isfinite(res.loss)) throw std::runtime_error("nonfinite loss");
  res.check_s+=std::chrono::duration<double>(Clock::now()-checks_start).count();
  return res;
}
static void read_vec(std::istream &f,Vec &v,size_t count) {
  v.resize(count);for(float &x:v) if(!(f>>x) || !std::isfinite(x)) throw std::runtime_error("invalid fixture tensor");
}
static Model read_model(std::istream &f,Shape &s) {
  if(!(f>>s.n>>s.c>>s.o>>s.h>>s.w>>s.kh>>s.kw>>s.sh>>s.sw>>s.ph>>s.pw>>s.dh>>s.dw>>s.g))
    throw std::runtime_error("invalid fixture header");
  s.validate();Model m;
  read_vec(f,m.x,size_t(s.n)*s.c*s.h*s.w);read_vec(f,m.w,size_t(s.o)*s.r());read_vec(f,m.b,s.o);
  read_vec(f,m.pw,size_t(s.a())*s.r());read_vec(f,m.pb,s.a());read_vec(f,m.target,size_t(s.n)*s.o*s.p());
  std::string extra;if(f>>extra) throw std::runtime_error("trailing fixture data");return m;
}
static void write_vec(std::ostream &f,const char *name,const Vec &v) {
  f<<name<<" "<<v.size();for(float x:v) f<<" "<<x;f<<"\n";
}
static void dump(const std::string &path,const Model &m,const Result &r) {
  std::ofstream f(path);if(!f) throw std::runtime_error("cannot open dump");f<<std::setprecision(9);
  write_vec(f,"x",m.x);write_vec(f,"w",m.w);write_vec(f,"b",m.b);write_vec(f,"pw",m.pw);write_vec(f,"pb",m.pb);write_vec(f,"target",m.target);
  write_vec(f,"y",r.y);write_vec(f,"dx",r.dx);write_vec(f,"dw",r.dw);write_vec(f,"db",r.db);
  write_vec(f,"doffset",r.doffset);write_vec(f,"dmask",r.dmask);write_vec(f,"dpw",r.dpw);write_vec(f,"dpb",r.dpb);
  write_vec(f,"offset",r.offset);write_vec(f,"mask",r.mask);f<<"loss 1 "<<r.loss<<"\n";
  if(!f) throw std::runtime_error("dump write failure");
}
int main(int argc,char **argv) {
  try {
    Shape s;bool smoke=false;std::string fixture,dump_path;size_t thread_cap=261120;
    for(int i=1;i<argc;++i) {
      std::string a=argv[i];
      if(a=="--smoke") smoke=true;
      else if((a=="--fixture" || a=="--dump" || a=="--cuda-threads") && i+1<argc) {
        std::string v=argv[++i];
        if(a=="--fixture") fixture=v;else if(a=="--dump") dump_path=v;
        else {size_t consumed=0;thread_cap=std::stoull(v,&consumed);if(consumed!=v.size() || !thread_cap || thread_cap%256 || thread_cap>16777216) throw std::runtime_error("invalid CUDA thread cap");}
      } else throw std::runtime_error("usage: main [--smoke] [--cuda-threads N] [--fixture FILE] [--dump FILE]");
    }
    if(smoke) {s.n=10;s.c=4;s.o=4;s.h=5;s.w=6;}
    s.validate();Model m;
    if(!fixture.empty()) {std::ifstream f(fixture);if(!f) throw std::runtime_error("cannot open fixture");m=read_model(f,s);}
    else m=initialize(s,thread_cap);
    auto start=Clock::now();Result r=evaluate(s,m,!dump_path.empty());
    double seconds=std::chrono::duration<double>(Clock::now()-start).count()-r.check_s;
    std::printf("Total kernel execution time in the backward phase: %lf (ms)\n",r.ms);
    std::printf("Mean error: %.9g\n",r.loss);
    std::printf("Serial forward and backward execution time: %.9f (s)\n",seconds);
    std::printf("Finite checks: PASS\n");
    if(r.checked) std::printf("Independent reference samples: PASS (%zu values)\n",r.checked);
    if(!dump_path.empty()) dump(dump_path,m,r);
    return 0;
  } catch(const std::exception &e) {std::fprintf(stderr,"FAIL: %s\n",e.what());return 1;}
}
