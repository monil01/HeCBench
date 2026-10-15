#include <cassert>
#include <cstdio>
#include "utils.h"
#include "hypterm.h"
#include "state_io.h"
#include <string>
#include <cstring>

static void release_fields(double* fields[18]){for(int i=0;i<18;++i)delete[] fields[i];}

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  int repeat;
  try{std::size_t used=0;repeat=std::stoi(argv[1],&used);if(used!=std::strlen(argv[1])||repeat<=0)return 1;}catch(...){return 1;}
  double* storage[18]={};
  for(int i=0;i<18;++i){storage[i]=i<8?getRandom3DArray<double>(D,D,D):getZero3DArray<double>(D,D,D);if(!storage[i]){release_fields(storage);std::fprintf(stderr,"Hypterm allocation failed\n");return 1;}}


  double (*cons_1)[D][D] = (double (*)[D][D]) storage[0];
  double (*cons_2)[D][D] = (double (*)[D][D]) storage[1];
  double (*cons_3)[D][D] = (double (*)[D][D]) storage[2];
  double (*cons_4)[D][D] = (double (*)[D][D]) storage[3];
  double (*q_1)[D][D] = (double (*)[D][D]) storage[4];
  double (*q_2)[D][D] = (double (*)[D][D]) storage[5];
  double (*q_3)[D][D] = (double (*)[D][D]) storage[6];
  double (*q_4)[D][D] = (double (*)[D][D]) storage[7];
  double (*flux_0)[D][D] = (double (*)[D][D]) storage[8];
  double (*flux_1)[D][D] = (double (*)[D][D]) storage[9];
  double (*flux_2)[D][D] = (double (*)[D][D]) storage[10];
  double (*flux_3)[D][D] = (double (*)[D][D]) storage[11];
  double (*flux_4)[D][D] = (double (*)[D][D]) storage[12];
  double (*flux_gold_0)[D][D] = (double (*)[D][D]) storage[13];
  double (*flux_gold_1)[D][D] = (double (*)[D][D]) storage[14];
  double (*flux_gold_2)[D][D] = (double (*)[D][D]) storage[15];
  double (*flux_gold_3)[D][D] = (double (*)[D][D]) storage[16];
  double (*flux_gold_4)[D][D] = (double (*)[D][D]) storage[17];
  double dxinv[3];
  dxinv[0] = 0.01f;
  dxinv[1] = 0.02f;
  dxinv[2] = 0.03f;

  reference ((double*)flux_gold_0, (double*)flux_gold_1, (double*)flux_gold_2, (double*)flux_gold_3, (double*)flux_gold_4,
             (double*)cons_1, (double*)cons_2, (double*)cons_3, (double*)cons_4,
             (double*)q_1, (double*)q_2, (double*)q_3, (double*)q_4, dxinv, D);

  try{offload ((double*)flux_0, (double*)flux_1, (double*)flux_2, (double*)flux_3, (double*)flux_4,
           (double*)cons_1, (double*)cons_2, (double*)cons_3, (double*)cons_4,
           (double*)q_1, (double*)q_2, (double*)q_3, (double*)q_4, dxinv[0], dxinv[1], dxinv[2], D, D, D, repeat);}catch(const std::exception& error){std::fprintf(stderr,"Hypterm: %s\n",error.what());release_fields(storage);return 1;}

  double error;bool ok=true;
  printf("Check flux_0\n");
  error = checkError3D<double> (D, D, (double*)flux_0, (double*)flux_gold_0, 4, D-4, 4, D-4, 4, D-4);
  printf("RMS Error : %e\n", error);
  ok=ok&&std::isfinite(error)&&error<=TOLERANCE;

  printf("Check flux_1\n");
  error = checkError3D<double> (D, D, (double*)flux_1, (double*)flux_gold_1, 4, D-4, 4, D-4, 4, D-4);
  printf("RMS Error : %e\n", error);
  ok=ok&&std::isfinite(error)&&error<=TOLERANCE;

  printf("Check flux_2\n");
  error = checkError3D<double> (D, D, (double*)flux_2, (double*)flux_gold_2, 4, D-4, 4, D-4, 4, D-4);
  printf("RMS Error : %e\n", error);
  ok=ok&&std::isfinite(error)&&error<=TOLERANCE;

  printf("Check flux_3\n");
  error = checkError3D<double> (D, D, (double*)flux_3, (double*)flux_gold_3, 4, D-4, 4, D-4, 4, D-4);
  printf("RMS Error : %e\n", error);
  ok=ok&&std::isfinite(error)&&error<=TOLERANCE;

  printf("Check flux_4\n");
  error = checkError3D<double> (D, D, (double*)flux_4, (double*)flux_gold_4, 4, D-4, 4, D-4, 4, D-4);
  printf("RMS Error : %e\n", error);
  ok=ok&&std::isfinite(error)&&error<=TOLERANCE;

  bool captured=hypterm_state(storage,dxinv,D,repeat);
  release_fields(storage);
 
  return ok&&captured?0:1;
}
