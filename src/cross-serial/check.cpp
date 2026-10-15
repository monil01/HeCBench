#include "cross.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <limits>
#include <vector>
#include <string>
#include <map>
#include <fstream>
#include <sstream>

static unsigned long long assertions=0;
static long double max_error[2]={},max_dot[2]={},max_norm[2]={};
static void require(bool ok,const char *what) {++assertions;if (!ok) throw std::runtime_error(what);}
struct Buffer {
  void *p;
  explicit Buffer(size_t bytes):p(std::malloc(bytes)){if(!p)throw std::bad_alloc();}
  ~Buffer(){std::free(p);}
};
static void put(void *p,size_t i,int dtype,long double x) {
  if(dtype)((double*)p)[i]=(double)x;else((float*)p)[i]=(float)x;
}
// Distinct LD determinant oracle: six signed permutations/cofactor basis,
// not production's rowwise cyclic implementation and not any kernel call.
static void determinant(const long double *a,const long double *b,long double *c) {
  const int permutation[6][3]={{0,1,2},{1,2,0},{2,0,1},{0,2,1},{2,1,0},{1,0,2}};
  c[0]=c[1]=c[2]=0;
  for(int k=0;k<6;++k) {
    int i=permutation[k][0],j=permutation[k][1],l=permutation[k][2];
    long double product=a[j]*b[l];
    c[i]+=k<3 ? product : -product;
  }
}
static void math_row(int dtype,const long double *a,const long double *b,const long double *actual) {
  long double ideal[3],reverse[3],scaled[3],twice_a[3];
  determinant(a,b,ideal);determinant(b,a,reverse);
  for(int i=0;i<3;++i)twice_a[i]=2*a[i];
  determinant(twice_a,b,scaled);
  long double da=0,db=0,nc=0,na=0,nb=0,ab=0;
  for(int i=0;i<3;++i) {
    require(std::isfinite(actual[i]),"finite actual output");
    long double error=std::fabs(actual[i]-ideal[i]);
    if(error>max_error[dtype])max_error[dtype]=error;
    require(error<=1e-3L,"independent determinant absolute source epsilon");
    require(std::fabs(actual[i]+reverse[i])<=1e-3L,"all actual antisymmetry");
    require(std::fabs(2*actual[i]-scaled[i])<=1e-3L,"all actual scaling");
    da+=actual[i]*a[i];db+=actual[i]*b[i];nc+=actual[i]*actual[i];
    na+=a[i]*a[i];nb+=b[i]*b[i];ab+=a[i]*b[i];
  }
  long double dot=std::fmax(std::fabs(da),std::fabs(db));
  if(dot>max_dot[dtype])max_dot[dtype]=dot;
  require(dot<=1e-3L,"all actual orthogonality absolute residual");
  long double norm=std::fabs(nc-(na*nb-ab*ab));
  if(norm>max_norm[dtype])max_norm[dtype]=norm;
  require(norm<=1e-3L,"all actual Gram/determinant norm identity");
}
static void validate(int dtype,int n,const void *a,const void *b,const void *out) {
  size_t bytes=(size_t)n*3*scalar_size(dtype);
  Buffer ref(bytes);source_cpu(dtype,n,ref.p,a,b);
  // Whole typed source comparison plus all mathematical fields, no sampling.
  require(std::memcmp(out,ref.p,bytes)==0,"full standalone source CPU output bits");
  for(int row=0;row<n;++row) {
    long double x[3],y[3],c[3];
    for(int k=0;k<3;++k) {
      size_t i=(size_t)row*3+k;
      x[k]=read_value(a,i,dtype);y[k]=read_value(b,i,dtype);c[k]=read_value(out,i,dtype);
      require(std::fabs(c[k]-read_value(ref.p,i,dtype))<=1e-3L,"source every component epsilon");
    }
    math_row(dtype,x,y,c);
  }
}
static uint64_t next_state(uint64_t *s) {*s=(*s*16807ULL)%2147483647ULL;return *s;}
static long double uniform(uint64_t *s,int dtype) {
  const uint64_t radix=2147483646ULL;
  if(!dtype) {
    float numerator=(float)(next_state(s)-1),denominator=(float)radix;
    float u=numerator/denominator;
    if(u>=1.f)u=std::nextafter(1.f,0.f);
    float product=u*4.f;
    return product+(-2.f);
  }
  uint64_t first=next_state(s)-1,second=next_state(s)-1;
  double high=(double)second*(double)radix;
  double numerator=(double)first+high;
  double denominator=(double)radix*(double)radix;
  double u=numerator/denominator;
  if(u>=1.)u=std::nextafter(1.,0.);
  double product=u*4.;
  return product+(-2.);
}
static void verify_rng(int dtype,int n,const void *a,const void *b) {
  require(std::default_random_engine::multiplier==16807 && std::default_random_engine::modulus==2147483647,
          "local default engine provenance differs; do not silently change source RNG");
  uint64_t state=123;
  for(size_t i=0;i<(size_t)n*3;++i) {
    long double av=uniform(&state,dtype),bv=uniform(&state,dtype);
    require(read_value(a,i,dtype)==av,"full source interleaved A RNG");
    require(read_value(b,i,dtype)==bv,"full source interleaved B RNG");
    require(av>=-2 && av<2 && bv>=-2 && bv<2,"generated range");
  }
  std::printf("RNG dtype=%d all=%zu interleavedvalues finalstate=%llu PASS\n",dtype,(size_t)n*6,(unsigned long long)state);
}
static void fixtures() {
  uint64_t state=1;
  const uint64_t known[]={16807,282475249,1622650073,984943658,1144108930};
  for(uint64_t x:known)require(next_state(&state)==x,"known minimum-standard LCG");
  const int sizes[]={1,2,3,127,255,256,257,511,512,513,1025};
  for(int dtype=0;dtype<2;++dtype) for(int n:sizes) {
    size_t bytes=(size_t)n*3*scalar_size(dtype);Buffer a(bytes),b(bytes),out(bytes);
    initialize(dtype,n,a.p,b.p);verify_rng(dtype,n,a.p,b.p);
    for(int variant=0;variant<3;++variant) for(int repeat=0;repeat<3;++repeat) {
      std::memset(out.p,0xff,bytes);
      execute(dtype,variant,n,out.p,a.p,b.p);
      validate(dtype,n,a.p,b.p,out.p);
    }
  }
  // Exact asymmetric orientations, zero/parallel/opposed, cancellation.
  const long double a[][3]={{1,0,0},{0,1,0},{0,0,1},{0,0,0},{1,2,-1},{1,1,1},{1,1.00000011920928955078125L,1},{-2,1,.5L}};
  const long double b[][3]={{0,1,0},{1,0,0},{1,0,0},{1,-1,2},{-1,-2,1},{2,2,2},{1,1,1},{.25L,-1,2}};
  for(int dtype=0;dtype<2;++dtype) {
    size_t bytes=8*3*scalar_size(dtype);Buffer x(bytes),y(bytes),out(bytes),reverse(bytes),scale(bytes),doubled(bytes);
    for(int row=0;row<8;++row)for(int k=0;k<3;++k){put(x.p,row*3+k,dtype,a[row][k]);put(y.p,row*3+k,dtype,b[row][k]);put(doubled.p,row*3+k,dtype,2*a[row][k]);}
    for(int variant=0;variant<3;++variant) {
      execute(dtype,variant,8,out.p,x.p,y.p);validate(dtype,8,x.p,y.p,out.p);
      execute(dtype,variant,8,reverse.p,y.p,x.p);
      execute(dtype,variant,8,scale.p,doubled.p,y.p);
      for(int i=0;i<24;++i) {
        require(read_value(reverse.p,i,dtype)==-read_value(out.p,i,dtype),"executed known antisymmetry");
        require(read_value(scale.p,i,dtype)==2*read_value(out.p,i,dtype),"executed known binary scaling");
      }
      // Source loads/computes all three before storing; legal contiguous alias.
      std::memcpy(reverse.p,x.p,bytes);execute(dtype,variant,8,reverse.p,reverse.p,y.p);
      require(std::memcmp(reverse.p,out.p,bytes)==0,"source in-place per-row prepublication loads");
    }
    // Component strides do NOT change the +3*row source base. Guarded storage.
    for(int stride:{-2,-1,0,1,2,3})for(int variant=0;variant<2;++variant) {
      int n=1,anchor=stride<0?-2*stride:0,span=15;
      Buffer left(span*scalar_size(dtype)),right(span*scalar_size(dtype)),actual(span*scalar_size(dtype)),expected(span*scalar_size(dtype));
      for(int i=0;i<span;++i){put(left.p,i,dtype,(i-4)*.125L);put(right.p,i,dtype,(5-i)*.25L);}
      std::memset(actual.p,0xa5,span*scalar_size(dtype));std::memset(expected.p,0xa5,span*scalar_size(dtype));
      void *xp=(char*)left.p+anchor*scalar_size(dtype),*yp=(char*)right.p+anchor*scalar_size(dtype);
      void *op=(char*)actual.p+anchor*scalar_size(dtype),*rp=(char*)expected.p+anchor*scalar_size(dtype);
      execute(dtype,variant,n,op,xp,yp,stride,stride,stride);
      source_cpu(dtype,n,rp,xp,yp,stride,stride,stride);
      require(std::memcmp(actual.p,expected.p,span*scalar_size(dtype))==0,"strides including negative/zero source defined single row + guardbytes");
    }
    // Distinct row bases and stride2: no overlapping writes (stride not /3).
    Buffer left(16*scalar_size(dtype)),right(16*scalar_size(dtype)),actual(16*scalar_size(dtype)),expected(16*scalar_size(dtype));
    for(int i=0;i<16;++i){put(left.p,i,dtype,(i%5-2)*.25L);put(right.p,i,dtype,(i%7-3)*.125L);}
    for(int variant=0;variant<2;++variant){std::memset(actual.p,0xa5,16*scalar_size(dtype));std::memset(expected.p,0xa5,16*scalar_size(dtype));execute(dtype,variant,4,actual.p,left.p,right.p,2,2,1);source_cpu(dtype,4,expected.p,left.p,right.p,2,2,1);require(std::memcmp(actual.p,expected.p,16*scalar_size(dtype))==0,"multirow +3*row with nonunit component stride and guards");}
  }
}
struct View {std::string file;size_t bytes;};
static void load(const std::string &root,const View &v,void *p,size_t bytes) {
  require(v.bytes==bytes,"actual capture length");std::ifstream f(root+"/"+v.file,std::ios::binary);
  if(!f.read((char*)p,bytes) || f.peek()!=EOF)throw std::runtime_error("actual raw capture length/read");
}
static void capture(const std::string &root,const std::string &label,int n) {
  std::ifstream meta(root+"/fields.tsv");if(!meta)throw std::runtime_error("missing capture descriptors");
  std::map<std::string,View> views;std::string line;
  while(std::getline(meta,line)) {
    std::istringstream in(line);std::string tag,field,file,proof;int type;size_t bytes;
    if(!(in>>tag>>type>>field>>file>>bytes>>proof))throw std::runtime_error("capture descriptor syntax");
    if(tag==label) {
      require(proof=="whole-byte-equal" || proof=="full-actual-write","lossless actual capture proof");
      std::string key=std::to_string(type)+"/"+field;
      require(!views.count(key),"no duplicate actual view");views[key]={file,bytes};
    }
  }
  require(views.size()==10,"all5actual fields BOTH types");
  for(int dtype=0;dtype<2;++dtype) {
    size_t bytes=(size_t)n*3*scalar_size(dtype);Buffer a(bytes),b(bytes),out(bytes);std::string prefix=std::to_string(dtype)+"/";
    load(root,views.at(prefix+"a"),a.p,bytes);load(root,views.at(prefix+"b"),b.p,bytes);verify_rng(dtype,n,a.p,b.p);
    for(const char *field:{"o","o2","o3"}) {
      load(root,views.at(prefix+field),out.p,bytes);validate(dtype,n,a.p,b.p,out.p);
      std::printf("capture label=%s dtype=%d field=%s all%zu components source+determinant+orthogonality+scale+antisymmetry PASS\n",label.c_str(),dtype,field,(size_t)n*3);
    }
  }
}
int main(int argc,char **argv) {
  try {
    if(argc==1)fixtures();
    else if(argc==5 && std::string(argv[1])=="--capture") {
      char *end=nullptr;long n=std::strtol(argv[4],&end,10);
      if(end==argv[4] || *end || n<=0 || n>INT32_MAX/24)throw std::runtime_error("capture row shape");
      capture(argv[2],argv[3],(int)n);
    } else throw std::runtime_error("usage: check [--capture DIR LABEL N]");
    for(int dtype=0;dtype<2;++dtype)std::printf("dtype=%d max_abs_LD_det=%.21Lg max_abs_dot=%.21Lg max_abs_Gram=%.21Lg calls=%llu,%llu,%llu\n",dtype,max_error[dtype],max_dot[dtype],max_norm[dtype],(unsigned long long)call_count(dtype,0),(unsigned long long)call_count(dtype,1),(unsigned long long)call_count(dtype,2));
    std::printf("PASS assertions=%llu\n",assertions);return 0;
  } catch(const std::exception &e){std::fprintf(stderr,"FAIL %s assertions=%llu\n",e.what(),assertions);return 1;}
}
