#ifndef __XSBENCH_HEADER_H__
#define __XSBENCH_HEADER_H__

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <string.h>
#include <strings.h>
#include <math.h>
#include <assert.h>
#include <stdint.h>
#include <chrono> 
#include <climits>

static inline void *xs_alloc(size_t bytes) {
  void *p=malloc(bytes?bytes:1);
  if(!p) {fprintf(stderr,"XSBench allocation failed\n");exit(1);}
  return p;
}
static inline void *xs_calloc(size_t count,size_t bytes) {
  if(bytes&&count>SIZE_MAX/bytes) {fprintf(stderr,"XSBench allocation overflow\n");exit(1);}
  void *p=calloc(count?count:1,bytes?bytes:1);
  if(!p) {fprintf(stderr,"XSBench allocation failed\n");exit(1);}
  return p;
}

// Papi Header
#ifdef PAPI
#include "papi.h"
#endif

// Grid types
#define UNIONIZED 0
#define NUCLIDE 1
#define HASH 2

// Simulation types
#define HISTORY_BASED 1
#define EVENT_BASED 2

// Binary Mode Type
#define NONE 0
#define READ 1
#define WRITE 2

// Starting Seed
#define STARTING_SEED 1070



// Structures
typedef struct{
  double energy;
  double total_xs;
  double elastic_xs;
  double absorbtion_xs;
  double fission_xs;
  double nu_fission_xs;
} NuclideGridPoint;

typedef struct{
  int nthreads;
  long n_isotopes;
  long n_gridpoints;
  int lookups;
  char * HM;
  int grid_type; // 0: Unionized Grid (default)    1: Nuclide Grid
  int hash_bins;
  int particles;
  int simulation_method;
  int binary_mode;
  int kernel_id;
  int kernel_repeat;
} Inputs;

typedef struct{
  int * num_nucs;                     // Length = length_num_nucs;
  double * concs;                     // Length = length_concs
  int * mats;                         // Length = length_mats
  double * unionized_energy_array;    // Length = length_unionized_energy_array
  int * index_grid;                   // Length = length_index_grid
  NuclideGridPoint * nuclide_grid;    // Length = length_nuclide_grid
  long length_num_nucs;
  long length_concs;
  long length_mats;
  long length_unionized_energy_array;
  long length_index_grid;
  long length_nuclide_grid;
  int max_num_nucs;
  double * p_energy_samples;
  long length_p_energy_samples;
  int * mat_samples;
  long length_mat_samples;
} SimulationData;

// io.c
void logo(int version);
void center_print(const char *s, int width);
void border_print(void);
void fancy_int(long a);
Inputs read_CLI( int argc, char * argv[] );
void print_CLI_error(void);
void print_inputs(Inputs in, int nprocs, int version);
int print_results( Inputs in, int mype, double runtime, int nprocs,
                   unsigned long long *vhash, double time );
void binary_write( Inputs in, SimulationData SD );
SimulationData binary_read( Inputs in );

// Simulation.c
unsigned long long run_event_based_simulation(Inputs in, SimulationData SD, int mype, double * kernel_init_time);
unsigned long long run_event_based_simulation(Inputs in, SimulationData SD, int mype);

 
int pick_mat(unsigned long * seed);
 
double LCG_random_double(uint64_t * seed);
 
uint64_t fast_forward_LCG(uint64_t seed, uint64_t n);
 
long grid_search( long n, double quarry, const double * A);
 
void calculate_micro_xs(   double p_energy, int nuc, long n_isotopes,
    long n_gridpoints,
    const double *  egrid, const int *  index_data,
    const NuclideGridPoint *  nuclide_grids,
    long idx, double *  xs_vector, int grid_type, int hash_bins );
 
void calculate_macro_xs( double p_energy, int mat, long n_isotopes,
    long n_gridpoints, const int *  num_nucs,
    const double *  concs,
    const double *  egrid, const int *  index_data,
    const NuclideGridPoint *  nuclide_grids,
    const int *  mats,
    double * macro_xs_vector, int grid_type, int hash_bins, int max_num_nucs );

// GridInit.c

SimulationData grid_init_do_not_profile( Inputs in, int mype );

// XSutils.c
int NGP_compare( const void * a, const void * b );
int double_compare(const void * a, const void * b);
size_t estimate_mem_usage( Inputs in );
double get_time(void);

// Materials.c
int * load_num_nucs(long n_isotopes);
int * load_mats( int * num_nucs, long n_isotopes, int * max_num_nucs );
double * load_concs( int * num_nucs, int max_num_nucs );

// binary search for energy on nuclide energy grid
// This funciton is defined in the header, as it is also used by the
// initialization region of the program.
 
inline long grid_search_nuclide( long n, double quarry, const NuclideGridPoint * A, long low, long high)
{
  long lowerLimit = low;
  long upperLimit = high;
  long examinationPoint;
  long length = upperLimit - lowerLimit;

  while( length > 1 )
  {
    examinationPoint = lowerLimit + ( length / 2 );

    if( A[examinationPoint].energy > quarry )
      upperLimit = examinationPoint;
    else
      lowerLimit = examinationPoint;

    length = upperLimit - lowerLimit;
  }

  return lowerLimit;
}
#endif
