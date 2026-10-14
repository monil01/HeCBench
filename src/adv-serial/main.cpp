// Serial translation of the active CPU path in ../adv-omp/main.cpp.
// See LICENSE for the source copyright and redistribution terms.
#include <iostream>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <climits>
#include <cerrno>
#include "parameters.h"


#include "reference.h"

dfloat *drandAlloc(int N){
  dfloat *v = (dfloat*) malloc(N * sizeof(dfloat));
  if (!v) { std::fprintf(stderr, "Allocation failed\n"); std::exit(1); }
  for(int n = 0; n < N; ++n) v[n] = drand48();
  return v;
}

// Same active OMP per-element arithmetic, with all work executed sequentially.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void advection(int Nelements, const dfloat *vgeo, const dfloat *cubvgeo,
                      const dfloat *cubDiffInterpT, const dfloat *cubInterpT,
                      int offset, const dfloat *u, dfloat *adv) {
      // Serial per-element CPU path, retaining all original stages.
      {
        const int cQ = p_cubNq;
        const int cQ2 = p_cubNq * p_cubNq;
        const int cNp = p_cubNp;
        const int Nq = p_Nq;
        const int Nq2 = p_Nq * p_Nq;
        const int tmpSz = p_cubNq * p_cubNq * p_cubNq;

        {
          dfloat* cU = (dfloat*)malloc(cNp * sizeof(dfloat));
          dfloat* cV = (dfloat*)malloc(cNp * sizeof(dfloat));
          dfloat* cW = (dfloat*)malloc(cNp * sizeof(dfloat));
          dfloat* rU_l = (dfloat*)malloc(cNp * sizeof(dfloat));
          dfloat* rV_l = (dfloat*)malloc(cNp * sizeof(dfloat));
          dfloat* rW_l = (dfloat*)malloc(cNp * sizeof(dfloat));
          dfloat* tmp1 = (dfloat*)malloc(tmpSz * sizeof(dfloat));
          dfloat* tmp2 = (dfloat*)malloc(tmpSz * sizeof(dfloat));

          for (int e = 0; e < Nelements; ++e) {
            for (int field = 0; field < 3; field++) {
              const dfloat* Uf = u + field * offset + e * p_Np;
              dfloat* cf = (field==0) ? cU : (field==1) ? cV : cW;
              for (int c = 0; c < Nq; c++)
              for (int j = 0; j < Nq; j++)
              for (int i = 0; i < cQ; i++) {
                dfloat val = 0;
                for (int a = 0; a < Nq; a++)
                  val += cubInterpT[a*cQ + i] * Uf[c*Nq2 + j*Nq + a];
                tmp1[c*Nq*cQ + j*cQ + i] = val;
              }
              for (int c = 0; c < Nq; c++)
              for (int j = 0; j < cQ; j++)
              for (int i = 0; i < cQ; i++) {
                dfloat val = 0;
                for (int b = 0; b < Nq; b++)
                  val += cubInterpT[b*cQ + j] * tmp1[c*Nq*cQ + b*cQ + i];
                tmp2[c*cQ2 + j*cQ + i] = val;
              }
              for (int k = 0; k < cQ; k++)
              for (int j = 0; j < cQ; j++)
              for (int i = 0; i < cQ; i++) {
                dfloat val = 0;
                for (int c = 0; c < Nq; c++)
                  val += cubInterpT[c*cQ + k] * tmp2[c*cQ2 + j*cQ + i];
                cf[k*cQ2 + j*cQ + i] = val;
              }
            }
            for (int k = 0; k < cQ; k++)
            for (int j = 0; j < cQ; j++)
            for (int i = 0; i < cQ; i++) {
              dfloat Udr=0, Vdr=0, Wdr=0;
              for (int n = 0; n < cQ; n++) {
                dfloat Din = cubDiffInterpT[i*cQ + n];
                Udr += Din * cU[k*cQ2 + j*cQ + n];
                Vdr += Din * cV[k*cQ2 + j*cQ + n];
                Wdr += Din * cW[k*cQ2 + j*cQ + n];
              }
              dfloat Uds=0, Vds=0, Wds=0;
              for (int n = 0; n < cQ; n++) {
                dfloat Djn = cubDiffInterpT[j*cQ + n];
                Uds += Djn * cU[k*cQ2 + n*cQ + i];
                Vds += Djn * cV[k*cQ2 + n*cQ + i];
                Wds += Djn * cW[k*cQ2 + n*cQ + i];
              }
              dfloat Udt=0, Vdt=0, Wdt=0;
              for (int n = 0; n < cQ; n++) {
                dfloat Dkn = cubDiffInterpT[k*cQ + n];
                Udt += Dkn * cU[n*cQ2 + j*cQ + i];
                Vdt += Dkn * cV[n*cQ2 + j*cQ + i];
                Wdt += Dkn * cW[n*cQ2 + j*cQ + i];
              }
              const int gid = e * p_cubNp * p_Nvgeo + k*cQ2 + j*cQ + i;
              const dfloat drdx = cubvgeo[gid + p_RXID*p_cubNp];
              const dfloat drdy = cubvgeo[gid + p_RYID*p_cubNp];
              const dfloat drdz = cubvgeo[gid + p_RZID*p_cubNp];
              const dfloat dsdx = cubvgeo[gid + p_SXID*p_cubNp];
              const dfloat dsdy = cubvgeo[gid + p_SYID*p_cubNp];
              const dfloat dsdz = cubvgeo[gid + p_SZID*p_cubNp];
              const dfloat dtdx = cubvgeo[gid + p_TXID*p_cubNp];
              const dfloat dtdy = cubvgeo[gid + p_TYID*p_cubNp];
              const dfloat dtdz = cubvgeo[gid + p_TZID*p_cubNp];
              const dfloat JW = cubvgeo[gid + p_JWID*p_cubNp];
              const dfloat Un = cU[k*cQ2 + j*cQ + i];
              const dfloat Vn = cV[k*cQ2 + j*cQ + i];
              const dfloat Wn = cW[k*cQ2 + j*cQ + i];
              const dfloat Uhat = JW*(Un*drdx + Vn*drdy + Wn*drdz);
              const dfloat Vhat = JW*(Un*dsdx + Vn*dsdy + Wn*dsdz);
              const dfloat What = JW*(Un*dtdx + Vn*dtdy + Wn*dtdz);
              const int cidx = k*cQ2 + j*cQ + i;
              rU_l[cidx] = Uhat*Udr + Vhat*Uds + What*Udt;
              rV_l[cidx] = Uhat*Vdr + Vhat*Vds + What*Vdt;
              rW_l[cidx] = Uhat*Wdr + Vhat*Wds + What*Wdt;
            }
            dfloat t_projU[8][8], t_projV[8][8], t_projW[8][8];
            dfloat s_projU[8][8], s_projV[8][8], s_projW[8][8];
            for (int c = 0; c < Nq; c++) {
              for (int j = 0; j < 8; j++)
              for (int i = 0; i < 8; i++) {
                dfloat vU=0, vV=0, vW=0;
                for (int k = 0; k < cQ; k++) {
                  dfloat Ikc = cubInterpT[c*cQ + k];
                  vU += Ikc * rU_l[k*cQ2 + j*cQ + i];
                  vV += Ikc * rV_l[k*cQ2 + j*cQ + i];
                  vW += Ikc * rW_l[k*cQ2 + j*cQ + i];
                }
                t_projU[j][i] = vU;
                t_projV[j][i] = vV;
                t_projW[j][i] = vW;
              }
              for (int j = 0; j < Nq; j++)
              for (int i = 0; i < 8; i++) {
                dfloat vU=0, vV=0, vW=0;
                for (int k = 0; k < 8; k++) {
                  dfloat Ijb = cubInterpT[j*cQ + k];
                  vU += Ijb * t_projU[k][i];
                  vV += Ijb * t_projV[k][i];
                  vW += Ijb * t_projW[k][i];
                }
                s_projU[j][i] = vU;
                s_projV[j][i] = vV;
                s_projW[j][i] = vW;
              }
              for (int j = 0; j < Nq; j++)
              for (int i = 0; i < Nq; i++) {
                dfloat vU=0, vV=0, vW=0;
                for (int k = 0; k < 8; k++) {
                  dfloat Iia = cubInterpT[i*cQ + k];
                  vU += Iia * s_projU[j][k];
                  vV += Iia * s_projV[j][k];
                  vW += Iia * s_projW[j][k];
                }
                const int gid = e*p_Np*p_Nvgeo + c*Nq2 + j*Nq + i;
                const dfloat IJW = vgeo[gid + p_IJWID*p_Np];
                const int id = e*p_Np + c*Nq2 + j*Nq + i;
                adv[id + 0*offset] = IJW * vU;
                adv[id + 1*offset] = IJW * vV;
                adv[id + 2*offset] = IJW * vW;
              }
            }
          }
          free(cU); free(cV); free(cW);
          free(rU_l); free(rV_l); free(rW_l);
          free(tmp1); free(tmp2);
        }
      }

}

static bool native_equal(dfloat actual, dfloat expected) {
  return std::isfinite(actual) && std::isfinite(expected) &&
         std::fabs(actual - expected) <= 1e-4;
}

static int parse_positive(const char *text) {
  char *end;
  errno = 0;
  long value = std::strtol(text, &end, 10);
  if (errno || end == text || *end || value <= 0 || value > INT_MAX) {
    std::fprintf(stderr, "Expected a positive integer: %s\n", text);
    std::exit(1);
  }
  return static_cast<int>(value);
}

int main(int argc, char **argv) {

  if (argc < 4 || argc > 5) {
    printf("Usage: ./adv N cubN numElements [nRepetitions]\n");
    exit(-1);
  }

  const int N = parse_positive(argv[1]);
  if (N != 7 || parse_positive(argv[2]) != 15) {
    std::fprintf(stderr, "This source kernel requires N=7 and cubN=15\n");
    return 1;
  }
  const int cubN = parse_positive(argv[2]);
  const dlong Nelements = parse_positive(argv[3]);
  int Ntests = 1;

  if(argc >= 5) Ntests = parse_positive(argv[4]);

  // Keep original signed-int geometry indexing and allocation products valid.
  if (Nelements > INT_MAX / (p_cubNp * p_Nvgeo)) {
    std::fprintf(stderr, "Too many elements for source indexing\n");
    return 1;
  }
  const int Nq = N+1;
  const int cubNq = cubN+1;
  const int Np = Nq*Nq*Nq;
  const int cubNp = cubNq*cubNq*cubNq;
  const dlong offset = Nelements*Np;

  printf("Data type in bytes: %zu\n", sizeof(dfloat));

  srand48(123);
  dfloat *vgeo           = drandAlloc(Np*Nelements*p_Nvgeo);
  dfloat *cubvgeo        = drandAlloc(cubNp*Nelements*p_Nvgeo);
  dfloat *cubDiffInterpT = drandAlloc(3*cubNp*Nelements);
  dfloat *cubInterpT     = drandAlloc(Np*cubNp);
  dfloat *u              = drandAlloc(3*Np*Nelements);
  dfloat *adv            = drandAlloc(3*Np*Nelements);
  dfloat *adv_ref        = drandAlloc(3*Np*Nelements);

  double elapsed;


  {
    auto start = std::chrono::steady_clock::now();

    // run kernel
    for(int test=0;test<Ntests;++test) {
      advection(Nelements, vgeo, cubvgeo, cubDiffInterpT, cubInterpT,
                offset, u, adv);

    }

    auto end = std::chrono::steady_clock::now();
    elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / Ntests;
  }

  reference(Nelements,
            vgeo,
            cubvgeo,
            cubDiffInterpT,
            cubInterpT,
            offset,
            u,
            adv_ref);

  bool ok = true;
  for (int i = 0; i < 3*Np*Nelements; i++) {
    if (!native_equal(adv[i], adv_ref[i])) {
      std::cout << i << " : " << adv[i] << " != " << adv_ref[i] << std::endl;
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  // statistics
  const dfloat GDOFPerSecond = (N*N*N)*Nelements/elapsed;
  std::cout << " NRepetitions=" << Ntests
            << " N=" << N
            << " cubN=" << cubN
            << " Nelements=" << Nelements
            << " elapsed time=" << elapsed
            << " GDOF/s=" << GDOFPerSecond
            << "\n";

  free(vgeo          );
  free(cubvgeo       );
  free(cubDiffInterpT);
  free(cubInterpT    );
  free(u             );
  free(adv           );
  free(adv_ref       );
  return 0; // Native source reports FAIL on stdout but returns zero.
}

