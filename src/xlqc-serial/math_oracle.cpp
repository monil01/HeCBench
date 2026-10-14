#include "math_oracle.h"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <vector>

static long double points[64],weights[64];
static const long double pi=3.141592653589793238462643383279502884L;
void oracle_init() {
  // Derive Gauss-Legendre nodes/weights from Legendre polynomials, NOT source
  // Rys coefficients, roots, incomplete gamma, Gaussian recurrences or GSL.
  for(unsigned i=0;i<64;++i) {
    long double z=cosl(pi*(i+.75L)/(64+.5L)),derivative=0;
    for(unsigned it=0;it<100;++it) {
      long double p=1,q=0;
      for(unsigned k=1;k<=64;++k) { long double r=q; q=p; p=((2*k-1)*z*q-(k-1)*r)/k; }
      derivative=64*(z*p-q)/(z*z-1);
      long double next=z-p/derivative;
      if(fabsl(next-z)<1e-19L) { z=next; break; }
      z=next;
      if(it==99) throw std::runtime_error("Legendre root failed to converge");
    }
    points[i]=(1+z)/2;
    weights[i]=1/((1-z*z)*derivative*derivative);
  }
}
long double oracle_boys(unsigned m,long double x) {
  long double sum=0;
  // Split the WHOLE integration domain for large x; no tail truncation.
  const unsigned parts=x>100?8:1;
  for(unsigned part=0;part<parts;++part) for(unsigned j=0;j<64;++j) {
    const long double t=(part+points[j])/parts;
    sum+=weights[j]/parts*powl(t,2*m)*expl(-x*t*t);
  }
  return sum;
}
static void polynomial(unsigned a,unsigned b,long double da,long double db,long double *c) {
  for(unsigned i=0;i<9;++i) c[i]=0;
  c[0]=1;
  unsigned degree=0;
  for(unsigned factor=0;factor<a+b;++factor) {
    const long double d=factor<a?da:db;
    ++degree;
    for(unsigned j=degree;j>0;--j) c[j]=c[j]*d+c[j-1];
    c[0]*=d;
  }
}
static long double normal_pair(unsigned a,unsigned b,long double da,long double db,long double variance) {
  long double c[9],moment=1,sum=0;
  polynomial(a,b,da,db,c);
  for(unsigned k=0;k<=a+b;k+=2) {
    if(k) moment*=variance*(k-1);
    sum+=c[k]*moment;
  }
  return sum;
}
static long double joint(unsigned a,unsigned b,unsigned c,unsigned d,long double ma,long double mb,
    long double ax,long double bx,long double cx,long double dx,long double v1,long double v2,long double cross) {
  long double first[9],second[9],mom[9][9]={};
  polynomial(a,b,ma-ax,ma-bx,first); polynomial(c,d,mb-cx,mb-dx,second);
  mom[0][0]=1;
  for(unsigned q=2;q<=c+d;q+=2) mom[0][q]=(q-1)*v2*mom[0][q-2];
  for(unsigned p=1;p<=a+b;++p) for(unsigned q=0;q<=c+d;++q) {
    if(p>=2) mom[p][q]+=(p-1)*v1*mom[p-2][q];
    if(q) mom[p][q]+=q*cross*mom[p-1][q-1];
  }
  long double sum=0;
  for(unsigned p=0;p<=a+b;++p) for(unsigned q=0;q<=c+d;++q) sum+=first[p]*second[q]*mom[p][q];
  return sum;
}
long double oracle_eri(const double *a,const double *b,const double *c,const double *d) {
  const long double A=(long double)a[6]+b[6],B=(long double)c[6]+d[6],rho=A*B/(A+B);
  long double P[3],Q[3],distance=0,constant=0;
  for(unsigned axis=0;axis<3;++axis) {
    P[axis]=(a[6]*static_cast<long double>(a[axis])+b[6]*static_cast<long double>(b[axis]))/A;
    Q[axis]=(c[6]*static_cast<long double>(c[axis])+d[6]*static_cast<long double>(d[axis]))/B;
    distance+=(P[axis]-Q[axis])*(P[axis]-Q[axis]);
    constant+=(long double)a[6]*b[6]/A*powl((long double)a[axis]-b[axis],2)
      +(long double)c[6]*d[6]/B*powl((long double)c[axis]-d[axis],2);
  }
  long double sum=0;
  for(unsigned node=0;node<64;++node) {
    long double v=points[node]*points[node],factor=weights[node]*expl(-rho*distance*v);
    for(unsigned axis=0;axis<3;++axis) {
      const long double m1=P[axis]+B/(A+B)*v*(Q[axis]-P[axis]);
      const long double m2=Q[axis]+A/(A+B)*v*(P[axis]-Q[axis]);
      factor*=joint(a[axis+3],b[axis+3],c[axis+3],d[axis+3],m1,m2,
        a[axis],b[axis],c[axis],d[axis],(1-B/(A+B)*v)/(2*A),(1-A/(A+B)*v)/(2*B),v/(2*(A+B)));
    }
    sum+=factor;
  }
  return 2*powl(pi,2.5L)/(A*B*sqrtl(A+B))*expl(-constant)*a[7]*b[7]*c[7]*d[7]*sum;
}
long double oracle_overlap(const double *a,const double *b) {
  const long double A=(long double)a[6]+b[6];
  long double result=powl(pi/A,1.5L)*a[7]*b[7];
  for(unsigned axis=0;axis<3;++axis) {
    const long double P=((long double)a[6]*a[axis]+(long double)b[6]*b[axis])/A;
    result*=expl(-(long double)a[6]*b[6]/A*powl((long double)a[axis]-b[axis],2))
      *normal_pair(a[axis+3],b[axis+3],P-a[axis],P-b[axis],1/(2*A));
  }
  return result;
}
long double oracle_kinetic(const double *a,const double *b) {
  long double sum=0;
  for(unsigned axis=0;axis<3;++axis) {
    const unsigned degree=b[axis+3];
    double shifted[8]; std::copy(b,b+8,shifted);
    sum+=(long double)b[6]*(2*degree+1)*oracle_overlap(a,b);
    shifted[axis+3]+=2;
    sum-=2*(long double)b[6]*b[6]*oracle_overlap(a,shifted);
    if(degree>=2) { shifted[axis+3]=degree-2; sum-=(long double)degree*(degree-1)/2*oracle_overlap(a,shifted); }
  }
  return sum;
}
long double oracle_attraction(const double *a,const double *b,const double *centre) {
  const long double A=(long double)a[6]+b[6];
  long double P[3],constant=0,distance=0,sum=0;
  for(unsigned axis=0;axis<3;++axis) {
    P[axis]=((long double)a[6]*a[axis]+(long double)b[6]*b[axis])/A;
    constant+=(long double)a[6]*b[6]/A*powl((long double)a[axis]-b[axis],2);
    distance+=powl(P[axis]-centre[axis],2);
  }
  for(unsigned node=0;node<64;++node) {
    const long double v=points[node]*points[node];
    long double factor=weights[node]*expl(-A*v*distance);
    for(unsigned axis=0;axis<3;++axis) {
      const long double mean=P[axis]+v*(centre[axis]-P[axis]);
      factor*=normal_pair(a[axis+3],b[axis+3],mean-a[axis],mean-b[axis],(1-v)/(2*A));
    }
    sum+=factor;
  }
  return -2*pi/A*expl(-constant)*a[7]*b[7]*sum;
}
void oracle_eigen(const long double *matrix,unsigned n,long double *values,long double *vectors) {
  std::vector<long double> a(matrix,matrix+n*n);
  std::fill(vectors,vectors+n*n,0);
  for(unsigned i=0;i<n;++i) vectors[i*n+i]=1;
  for(unsigned step=0;step<100000;++step) {
    unsigned p=0,q=0; long double maximum=0;
    for(unsigned i=0;i<n;++i) for(unsigned j=i+1;j<n;++j)
      if(fabsl(a[i*n+j])>maximum) { maximum=fabsl(a[i*n+j]); p=i; q=j; }
    if(maximum<1e-20L) break;
    const long double angle=.5L*atan2l(2*a[p*n+q],a[q*n+q]-a[p*n+p]);
    const long double c=cosl(angle),s=sinl(angle);
    const long double pp=a[p*n+p],qq=a[q*n+q],pq=a[p*n+q];
    for(unsigned i=0;i<n;++i) if(i!=p && i!=q) {
      const long double ip=a[i*n+p],iq=a[i*n+q];
      a[i*n+p]=a[p*n+i]=c*ip-s*iq; a[i*n+q]=a[q*n+i]=s*ip+c*iq;
    }
    a[p*n+p]=c*c*pp-2*c*s*pq+s*s*qq;
    a[q*n+q]=s*s*pp+2*c*s*pq+c*c*qq; a[p*n+q]=a[q*n+p]=0;
    for(unsigned i=0;i<n;++i) {
      const long double ip=vectors[i*n+p],iq=vectors[i*n+q];
      vectors[i*n+p]=c*ip-s*iq; vectors[i*n+q]=s*ip+c*iq;
    }
    if(step==99999) throw std::runtime_error("Independent Jacobi did not converge");
  }
  for(unsigned i=0;i<n;++i) values[i]=a[i*n+i];
  for(unsigned i=0;i<n;++i) for(unsigned j=i+1;j<n;++j) if(values[j]<values[i]) {
    std::swap(values[i],values[j]);
    for(unsigned k=0;k<n;++k) std::swap(vectors[k*n+i],vectors[k*n+j]);
  }
}
