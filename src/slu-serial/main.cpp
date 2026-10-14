#include <iostream>
#include <vector>
#include <set>
#include <iomanip>
#include <cstring>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
#include "symbolic.h"
#include "numeric.h"
#include "Timer.h"
#include "preprocess.h"
#include "nicslu.h"

using namespace std;

void help_message()
{
  cout << endl;
  cout << "Sparse LU program V3.0" << endl;
  cout << "Usage: ./main -i inputfile" << endl;
  cout << "Additional usage: ./main -i inputfile -p" << endl;
  cout << "-p to enable perturbation" << endl;
}

struct DriverState {
  SNicsLU data{};
  double* ax=nullptr;
  unsigned *ai=nullptr,*ap=nullptr;
  ~DriverState(){if(data.flag)NicsLU_Destroy(&data);free(ax);free(ai);free(ap);}
};

static void export_result(const char* name,unsigned n,unsigned nnz,const vector<REAL>& initial,
                          const vector<REAL>& factors,const vector<REAL>& x) {
  FILE* f=fopen(name,"wb");if(!f)throw runtime_error("cannot open LU result export");
  const char magic[8]={'S','L','U','S','E','R','0','1'};
  uint32_t header[2]={n,nnz};
  bool ok=fwrite(magic,1,8,f)==8&&fwrite(header,4,2,f)==2;
  ok=fwrite(initial.data(),4,nnz,f)==nnz&&ok;
  ok=fwrite(factors.data(),4,nnz,f)==nnz&&ok;
  ok=fwrite(x.data(),4,n,f)==n&&ok;
  if(fclose(f)||!ok)throw runtime_error("incomplete LU export");
}

int main(int argc, char** argv) try
{
  Timer t;
  double utime;
  char *matrixName = NULL;
  bool PERTURB = false;

  DriverState owner;
  double*& ax=owner.ax;
  unsigned*& ai=owner.ai;
  unsigned*& ap=owner.ap;

  if (argc < 3) {
    help_message();
    return -1;
  }

  for (int i = 1; i < argc;) {
    if (strcmp(argv[i], "-i") == 0) {
      if(i+1 >= argc || matrixName!=NULL) {
        help_message();
        return -1;
      }
      matrixName = argv[i+1];
      i += 2;
    }
    else if (strcmp(argv[i], "-p") == 0) {
      PERTURB = true;
      i += 1;
    }        
    else {
      help_message();
      return -1;
    }
  }

  if(matrixName==NULL){help_message();return 1;}
  SNicsLU *nicslu = &owner.data;

  int err = preprocess(matrixName, nicslu, &ax, &ai, &ap);
  if (err) return 1;

  unsigned int n = nicslu->n;

  cout << "Matrix Row: " << n << endl;
  cout << "Original nonzero: " << nicslu->nnz << endl;

  t.start();
  Symbolic_Matrix A_sym(n, cout, cerr);
  A_sym.fill_in(ai, ap);
  t.elapsedUserTime(utime);
  cout << "Symbolic time: " << utime << " ms" << endl;

  t.start();
  A_sym.csr();
  t.elapsedUserTime(utime);
  cout << "CSR time: " << utime << " ms" << endl;

  t.start();
  A_sym.predictLU(ai, ap, ax);
  t.elapsedUserTime(utime);
  cout << "PredictLU time: " << utime << " ms" << endl;

  t.start();
  A_sym.leveling();
  t.elapsedUserTime(utime);
  cout << "Leveling time: " << utime << " ms" << endl;

#ifdef VERIFY
  A_sym.ABFTCalculateCCA();
#endif
  const char* dump=getenv("SLU_EXPORT");
  vector<REAL> initial;
  if(dump)initial=A_sym.val;

  t.start();
  LUonDevice(A_sym, cout, cerr, PERTURB);
  t.elapsedUserTime(utime);
  cout << "LU device offload time: " << utime << " ms" << endl;

#ifdef VERIFY
  A_sym.ABFTCheckResult();
  if(!A_sym.abft_passed)throw runtime_error("original ABFT tolerance failed");
#endif

  //solve Ax=b
  vector<REAL> b(n, 1.);
  vector<REAL> x = A_sym.solve(nicslu, b);
  for(REAL value:x)if(!isfinite(value))throw runtime_error("nonfinite solution");
  if(dump)export_result(dump,n,A_sym.nnz,initial,A_sym.val,x);
  {
    ofstream x_f("x.dat");
    if(!x_f)throw runtime_error("cannot open x.dat");
    for (double xx: x)
      x_f << xx << '\n';
    if(!x_f)throw runtime_error("cannot write x.dat");
  }
  return 0;
} catch(const exception& e) {
  cerr<<"SLU error: "<<e.what()<<endl;return 1;
}
