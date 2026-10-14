#include <vector>
#include <random>
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include "util.h"
#include "kernels.cpp"

static unsigned long long checked=0;
static float plus(float a,float b) { return static_cast<float>(static_cast<double>(a)+b); }
static float minus(float a,float b) { return static_cast<float>(static_cast<double>(a)-b); }
static float times(float a,float b) { return static_cast<float>(static_cast<double>(a)*b); }
static void equal(const std::vector<float> &a,const std::vector<float> &b) {
  for(size_t i=0;i<a.size();++i) { ++checked;
    if(!std::isfinite(a[i]) || std::memcmp(&a[i],&b[i],sizeof(float)))
      throw std::runtime_error("FP32 mismatch at "+std::to_string(i));
  }
}
static void derivative(const std::vector<float> &input,std::vector<float> &expected,
                       unsigned x,unsigned y,unsigned z,int axis,bool periodic) {
  unsigned dims[3]={x,y,z},strides[3]={1,x,x*y};
  for(unsigned k=0;k<z;++k) for(unsigned j=0;j<y;++j) for(unsigned i=0;i<x;++i) {
    unsigned coords[3]={i,j,k},q=coords[axis],length=dims[axis],stride=strides[axis];
    unsigned id=(k*y+j)*x+i;
    if(!periodic && q==0) expected[id]=minus(input[id+stride],input[id]);
    else if(!periodic && q==length-1) expected[id]=minus(input[id-stride],input[id]);
    else {
      unsigned left=q?id-stride:id+(length-1)*stride;
      unsigned right=q+1<length?id+stride:id-(length-1)*stride;
      expected[id]=plus(minus(input[right],times(2.f,input[id])),input[left]);
    }
  }
}
typedef void (*Derivative)(const float *,float *,unsigned,unsigned,unsigned,unsigned);
static void derivatives(const std::vector<float> &input,std::vector<float> &xx,
                        std::vector<float> &yy,std::vector<float> &zz,
                        unsigned x,unsigned y,unsigned z,unsigned p,bool periodic) {
  Derivative fs[3]={periodic?derivative_x2_pbc:derivative_x2_zeroflux,
                    periodic?derivative_y2_pbc:derivative_y2_zeroflux,
                    periodic?derivative_z2_pbc:derivative_z2_zeroflux};
  std::vector<float> expected(input.size());
  std::vector<float> *out[3]={&xx,&yy,&zz};
  for(int axis=0;axis<3;++axis) {
    fs[axis](input.data(),out[axis]->data(),x,y,z,p);
    derivative(input,expected,x,y,z,axis,periodic);
    equal(*out[axis],expected);
  }
}
static void phases(std::vector<float> a,std::vector<float> b,unsigned x,unsigned y,unsigned z,
                   unsigned pencils,bool periodic,unsigned steps) {
  size_t n=a.size();
  std::vector<float> xx(n),yy(n),zz(n),da(n),db(n),ra(n),rb(n),
                     expected(n),expectedRA(n),expectedRB(n),nextA(n),nextB(n);
  const float ca=.16f/(.5f*.5f),cb=.08f/(.5f*.5f),c1=.0392f,c2=.0649f,dt=.25f;
  for(unsigned t=0;t<steps;++t) {
    derivatives(a,xx,yy,zz,x,y,z,pencils,periodic);
    construct_laplacian(da.data(),xx.data(),yy.data(),zz.data(),n,ca);
    for(size_t i=0;i<n;++i) expected[i]=times(ca,plus(plus(xx[i],yy[i]),zz[i]));
    equal(da,expected);
    derivatives(b,xx,yy,zz,x,y,z,pencils,periodic);
    construct_laplacian(db.data(),xx.data(),yy.data(),zz.data(),n,cb);
    for(size_t i=0;i<n;++i) expected[i]=times(cb,plus(plus(xx[i],yy[i]),zz[i]));
    equal(db,expected);
    reaction_gray_scott(a.data(),b.data(),ra.data(),rb.data(),n,c1,c2);
    for(size_t i=0;i<n;++i) {
      float rate=times(times(a[i],b[i]),b[i]);
      expectedRA[i]=plus(-rate,times(c1,minus(1.f,a[i])));
      expectedRB[i]=minus(rate,times(plus(c1,c2),b[i]));
      nextA[i]=plus(a[i],times(plus(da[i],expectedRA[i]),dt));
      nextB[i]=plus(b[i],times(plus(db[i],expectedRB[i]),dt));
    }
    equal(ra,expectedRA); equal(rb,expectedRB);
    update(a.data(),b.data(),da.data(),db.data(),ra.data(),rb.data(),n,dt);
    equal(a,nextA); equal(b,nextB);
  }
  std::printf("all phases x=%u y=%u z=%u pencils=%u periodic=%d steps=%u exact\n",
              x,y,z,pencils,periodic,steps);
}
static void known(unsigned x,unsigned y,unsigned z,unsigned p) {
  size_t n=x*y*z; std::vector<float> field(n),xx(n),yy(n),zz(n),expected(n);
  for(bool periodic:{false,true}) {
    std::fill(field.begin(),field.end(),.5f);
    derivatives(field,xx,yy,zz,x,y,z,p,periodic);
    for(size_t i=0;i<n;++i) if(xx[i]!=0 || yy[i]!=0 || zz[i]!=0)
      throw std::runtime_error("constant derivative");
    for(unsigned k=0;k<z;++k) for(unsigned j=0;j<y;++j) for(unsigned i=0;i<x;++i)
      field[(k*y+j)*x+i]=i*i+2*j*j+3*k*k;
    derivatives(field,xx,yy,zz,x,y,z,p,periodic);
    std::vector<float> *out[3]={&xx,&yy,&zz};
    unsigned length[3]={x,y,z},stride[3]={1,x,x*y};
    for(unsigned axis=0;axis<3;++axis) {
      double conservation=0;
      for(unsigned id=0;id<n;++id) {
        unsigned q=(id/stride[axis])%length[axis];
        int value=2;
        if(q==0) value=periodic?(length[axis]-1)*(length[axis]-1)+1:1;
        else if(q==length[axis]-1) value=periodic?
          -(int)((length[axis]-1)*(length[axis]-1)+2*(length[axis]-1)-1):
          -(int)(2*(length[axis]-1)-1);
        float want=value*static_cast<int>(axis+1);
        if((*out[axis])[id]!=want) throw std::runtime_error("closed-form quadratic derivative");
        conservation+=(*out[axis])[id];
      }
      if(conservation!=0) throw std::runtime_error("discrete flux conservation");
    }
    std::vector<float> a(n,1),b(n,0);
    phases(a,b,x,y,z,p,periodic,3); // exact homogeneous equilibrium
    for(unsigned i=0;i<n;++i) { a[i]=.5f+(i%7)/64.f; b[i]=.125f+(i%5)/128.f; }
    phases(a,b,x,y,z,p,periodic,4);
  }
}
int main() {
  try {
    const unsigned n=128*128*128;
    std::vector<float> a(n),b(n);
    build_input_central_cube(n,128,128,128,a.data(),b.data(),1.f,0.f,.5f,.25f,.05f);
    phases(a,b,128,128,128,2,false,3);
    phases(a,b,128,128,128,2,true,2);
    known(2,2,2,1); known(3,5,7,1); known(6,8,5,2); known(8,6,9,2);
    // Complete260-entryperiodichalo at source128/pencils2 is checked above.
    unsigned rejects=0;
    float small[32]={0},destination[32]={0};
    try { derivative_x2_pbc(small,destination,1,2,2,1); } catch(const std::exception &) { ++rejects; }
    try { derivative_y2_zeroflux(small,destination,3,4,2,2); } catch(const std::exception &) { ++rejects; }
    try { derivative_z2_pbc(small,destination,2,2,2,0); } catch(const std::exception &) { ++rejects; }
    try { build_input_central_cube(8,2,2,2,small,small,1,0,.5,.25,.05); }
    catch(const std::exception &) { ++rejects; }
    if(rejects!=4) throw std::runtime_error("shape/cube guard");
    std::printf("PASS independent phase/R32/math values=%llu\n",checked);
  } catch(const std::exception &e) { std::fprintf(stderr,"FAIL %s\n",e.what()); return 1; }
}
