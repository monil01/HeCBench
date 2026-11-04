// Direct scalar translation of QRdel and QuarticSolver. See LICENSE.
#include "solver.h"
#include <cmath>
#include <vector>
#include <algorithm>
struct Work {
  std::vector<float> b,c,d,q,r,qi,ri,del,theta,sqrtq,x1,x2,x3,temp;
  explicit Work(int n):b(n),c(n),d(n),q(n),r(n),qi(n),ri(n),del(n),
    theta(n),sqrtq(n),x1(n),x2(n),x3(n),temp(n){}
};
static void solve(int first,int end,const float *A,const float *B,
                  const float *C,const float *D,float *out,Work &w) {
  for(int i=first;i<end;++i) {
    w.b[i]=0.75f*(B[i]/A[i]); w.c[i]=0.50f*(C[i]/A[i]); w.d[i]=0.25f*(D[i]/A[i]);
    w.q[i]=(w.c[i]/3.f)-(w.b[i]*w.b[i]/9.f);
    w.r[i]=(w.b[i]*w.c[i])/6.f-(w.b[i]*w.b[i]*w.b[i])/27.f-0.5f*w.d[i];
    // Positive-A minimization uses the declared derivative, not decimal-rounded invariants.
    // Preserve the unresolved negative-A calculation exactly.
    if(!(A[i]>0.f)) {
      w.q[i]=roundf(w.q[i]*1E5f)/1E5f; w.r[i]=roundf(w.r[i]*1E5f)/1E5f;
    }
    w.qi[i]=w.q[i]*w.q[i]*w.q[i]; w.ri[i]=w.r[i]*w.r[i];
    w.del[i]=w.ri[i]+w.qi[i];
  }
  for(int i=first;i<end;++i) {
    if(w.q[i]==0.f && w.r[i]==0.f) {
      // The depressed cubic is y^3=0; avoid the trigonometric 0/0.
      w.theta[i]=0.f; w.sqrtq[i]=0.f;
      w.x1[i]=w.x2[i]=w.x3[i]=-w.b[i]/3.f;
      out[i]=w.x1[i];
    } else if(A[i]>0.f ? (w.del[i]<=0.f && w.q[i]<0.f)
                       : w.del[i]<=1E-5f) {
      w.theta[i]=acosf(w.r[i]/sqrtf(-(w.q[i]*w.q[i]*w.q[i])));
      w.sqrtq[i]=2.f*sqrtf(-w.q[i]);
      w.x1[i]=w.sqrtq[i]*cosf(w.theta[i]/3.f)-w.b[i]/3.f;
      w.x2[i]=w.sqrtq[i]*cosf((w.theta[i]+2.f*3.1415927f)/3.f)-w.b[i]/3.f;
      w.x3[i]=w.sqrtq[i]*cosf((w.theta[i]+4.f*3.1415927f)/3.f)-w.b[i]/3.f;
      if(w.x1[i]<w.x2[i]) {w.temp[i]=w.x1[i];w.x1[i]=w.x2[i];w.x2[i]=w.temp[i];}
      if(w.x2[i]<w.x3[i]) {w.temp[i]=w.x2[i];w.x2[i]=w.x3[i];w.x3[i]=w.temp[i];}
      if(w.x1[i]<w.x2[i]) {w.temp[i]=w.x1[i];w.x1[i]=w.x2[i];w.x2[i]=w.temp[i];}
      float hi=w.x1[i],lo=w.x3[i];
      if(A[i]>0.f) {
        // Compare the declared quartic, not an antiderivative of its coefficients.
        out[i]=A[i]*(hi*hi*hi*hi-lo*lo*lo*lo)+
               B[i]*(hi*hi*hi-lo*lo*lo)+
               C[i]*(hi*hi-lo*lo)+D[i]*(hi-lo)<=0.f ? hi:lo;
      } else {
        // Negative-A quartics have no global minimum; preserve their old result
        // pending an explicit domain/output contract rather than inventing one.
        out[i]=A[i]*(hi*hi*hi*hi-lo*lo*lo*lo)/4.f+
               B[i]*(hi*hi*hi-lo*lo*lo)/3.f+
               C[i]*(hi*hi-lo*lo)/2.f+D[i]*(hi-lo)<=0.f ? hi:lo;
      }
    } else {
      w.x1[i]=cbrtf(w.r[i]+sqrtf(w.del[i]))+cbrtf(w.r[i]-sqrtf(w.del[i]))-w.b[i]/3.f;
      w.x2[i]=0;w.x3[i]=0;out[i]=w.x1[i];
    }
  }
}
void quartic_serial(int n,const float *a,const float *b,const float *c,
                    const float *d,float *out,bool partitions) {
  Work w(n);
  if(!partitions) solve(0,n,a,b,c,d,out,w);
  else {
    int size=n/4;
    for(int p=0;p<4;++p) solve(p*size,(p+1)*size,a,b,c,d,out,w);
    if(n%4) solve(4*size,n,a,b,c,d,out,w);
  }
}
