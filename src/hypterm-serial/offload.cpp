#include "hypterm.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <new>
extern "C" void offload (double *h_flux_0, double *h_flux_1, double *h_flux_2, double *h_flux_3, double *h_flux_4, double *h_cons_1, double *h_cons_2, double *h_cons_3, double *h_cons_4, double *h_q_1, double *h_q_2, double *h_q_3, double *h_q_4, double dxinv0, double dxinv1, double dxinv2, int L, int M, int N, int repeat) {

  if(L!=M||M!=N||N<9||N>308||repeat<=0){std::fprintf(stderr,"Unsupported Hypterm geometry/repetition\n");throw std::bad_alloc();}
  size_t vol = std::size_t(L)*M*N;
  size_t vol_size = sizeof(double) * vol;

  double *flux_0 = (double*) malloc (vol_size);
  double *flux_1 = (double*) malloc (vol_size);
  double *flux_2 = (double*) malloc (vol_size);
  double *flux_3 = (double*) malloc (vol_size);
  double *flux_4 = (double*) malloc (vol_size);

  if(!flux_0||!flux_1||!flux_2||!flux_3||!flux_4){free(flux_0);free(flux_1);free(flux_2);free(flux_3);free(flux_4);throw std::bad_alloc();}
  long t1 = 0, t2 = 0, t3 = 0;

  double *cons_1 = h_cons_1;
  double *cons_2 = h_cons_2;
  double *cons_3 = h_cons_3;
  double *cons_4 = h_cons_4;
  double *q_1 = h_q_1;
  double *q_2 = h_q_2;
  double *q_3 = h_q_3;
  double *q_4 = h_q_4;

  {
    for (int i = 0; i < repeat; i++) {
      memcpy (flux_0, h_flux_0, vol_size);
      memcpy (flux_1, h_flux_1, vol_size);
      memcpy (flux_2, h_flux_2, vol_size);
      memcpy (flux_3, h_flux_3, vol_size);
      memcpy (flux_4, h_flux_4, vol_size);

      auto start = std::chrono::steady_clock::now();
      hypterm_1(flux_0, flux_1, flux_2, flux_3, flux_4,
                cons_1, cons_2, cons_3, cons_4,
                q_1, q_2, q_3, q_4,
                dxinv0, dxinv1, dxinv2, L, M, N);
      auto end = std::chrono::steady_clock::now();
      t1 += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

      start = std::chrono::steady_clock::now();
      hypterm_2(flux_0, flux_1, flux_2, flux_3, flux_4,
                cons_1, cons_2, cons_3, cons_4,
                q_1, q_2, q_3, q_4,
                dxinv0, dxinv1, dxinv2, L, M, N);
      end = std::chrono::steady_clock::now();
      t2 += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

      start = std::chrono::steady_clock::now();
      hypterm_3(flux_0, flux_1, flux_2, flux_3, flux_4,
                cons_1, cons_2, cons_3, cons_4,
                q_1, q_2, q_3, q_4,
                dxinv0, dxinv1, dxinv2, L, M, N);
      end = std::chrono::steady_clock::now();
      t3 += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    }

    printf("Average kernel execution time (k1): %f (ms)\n", t1 * 1e-6 / repeat);
    printf("Average kernel execution time (k2): %f (ms)\n", t2 * 1e-6 / repeat);
    printf("Average kernel execution time (k3): %f (ms)\n", t3 * 1e-6 / repeat);
  }

  memcpy (h_flux_0, flux_0, vol_size);
  memcpy (h_flux_1, flux_1, vol_size);
  memcpy (h_flux_2, flux_2, vol_size);
  memcpy (h_flux_3, flux_3, vol_size);
  memcpy (h_flux_4, flux_4, vol_size);

  free(flux_0);
  free(flux_1);
  free(flux_2);
  free(flux_3);
  free(flux_4);
}
