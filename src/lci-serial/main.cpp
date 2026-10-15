#include <stdio.h>
#include <math.h>
#include <chrono>
#include <random>
#include <stdexcept>
#include "capture.h"
#include "tables.h"
#include "kernels.h"

const double t_init = .1;
const double t_final = 200;

void initial(double c[], int seed)
{
  std::mt19937 gen(seed);
  std::uniform_real_distribution<double> dis(-6.0, 6.0);
  std::uniform_real_distribution<double> temp(0.1, 0.9);
  for(int l = 1; l < L_max; l++) c[l] = dis(gen);
  c[0] = temp(gen) ; // random temperature
  c[L_max] = 0.0; //truncation; do not modify
}

#ifdef DUMP
void dump (FILE * out, double c[], double t)
{
  fprintf(out,"%.5e ", t);
  int L = (L_max > 4) ? 4 : L_max; // print a subset 
  for(int l = 0; l < L; l++)
  {
    fprintf(out,"%.5e ", c[l]);
  }
  fprintf(out,"\n");
  fflush(out);
}
#endif

int main (int argc, char* argv[]) try {
  (void)argv;
  if (argc != 1) { fprintf(stderr,"Usage: ./main (no arguments)\n"); return 1; }
  Capture evidence;

#ifdef DUMP
  FILE * outdata = fopen ("output.csv","wx");
  if (outdata == NULL) {
    printf("Failed to open file for write\n");
    return 1;
  }
#endif

  double tmin = t_init;
  double tmax = t_final;
  double delta_t = 0.1;

  int dimension = L_max;
  int seed = dimension;

  double *c, *n;
  c = (double*) malloc (sizeof(double) * (dimension+1));
  n = (double*) malloc (sizeof(double) * (dimension+1));
  if (!c || !n) { free(c); free(n); throw std::runtime_error("allocation failed"); }
  n[dimension] = 0.0; // Never written/read as an RHS by original 64-lane kernel.
  int all_nonfinite = 0;
  int calls = 0;

  {
    initial(c, seed);
    #ifdef DUMP
    dump(outdata,c,tmin);
    #endif
  
    float total_time = 0.f;
    for (double t_next = tmin + delta_t; t_next <= tmax; t_next += delta_t)
    {

      auto start = std::chrono::steady_clock::now();

      RHS_f (double_fact_table, fact_table, t_next, c, n);

      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      total_time += time;
      evidence.record(seed,t_next,c,n);
      ++calls;
      for (int l=0; l<dimension; ++l) if (!std::isfinite(n[l])) ++all_nonfinite;

      #ifdef DUMP
      dump(outdata,n,t_next);
      #endif

      initial(c, ++seed);
    }
    printf("Total kernel execution time %f (s)\n", total_time * 1e-9f);
    double checksum = 0.0;
    int nonfinite = 0;
    for (int i = 0; i < dimension; i++) {
      if (isfinite(n[i])) checksum += n[i];
      else nonfinite++;
    }
    printf("Finite checksum %.12e\n", checksum);
    printf("Nonfinite outputs %d\n", nonfinite);
    printf("CHECK COMPLETE\n");
    evidence.finish(seed,c);
    if (all_nonfinite || nonfinite || calls!=1999) {
      fprintf(stderr,"FAIL: calls=%d nonfinite_all_calls=%d\n",calls,all_nonfinite);
      free(c); free(n); return 2;
    }

    #ifdef DUMP
      if (fclose(outdata)) throw std::runtime_error("CSV close failed");
    #endif
  }

  free(c);
  free(n);

  return 0;
} catch (const std::exception& e) {
  fprintf(stderr,"lci: %s\n",e.what()); return 1;
}
