// Diagnostic-only full-trajectory gate. The driver calls this wrapper at every
// force evaluation; production main is linked only with force_kernel.cpp.
#include <vector>
#include <cstring>
#include <cstdlib>
#define force_kernel serial_force_kernel
#include "force_kernel.cpp"
#undef force_kernel
void source_force_kernel(int,int,int,double,double,int,int,double,
                         const double*,const double*,d_atom*);
void force_kernel(int N,int bs,int form,double cutoff,double alpha,int km,int ks,
                  double damp,const double *b,const double *rb,d_atom *atoms) {
  std::vector<d_atom> reference(atoms,atoms+N);
  serial_force_kernel(N,bs,form,cutoff,alpha,km,ks,damp,b,rb,atoms);
  source_force_kernel(N,bs,form,cutoff,alpha,km,ks,damp,b,rb,reference.data());
  for(int i=0;i<N;++i) for(int n=0;n<3;++n) {
    if(!std::isfinite(atoms[i].f[n]) ||
       memcmp(&atoms[i].f[n],&reference[i].f[n],sizeof(double))) {
      fprintf(stderr,"FAIL full-state source force atom %d component %d\n",i,n);exit(1);
    }
  }
  static unsigned long long calls=0,values=0;
  ++calls;values+=3ULL*N;
  printf("Source CPU gate: %llu calls, %llu force scalars exact/finite\n",calls,values);
}
