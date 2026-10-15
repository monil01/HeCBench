/*
 ** Code to implement a d2q9-bgk lattice boltzmann scheme.
 ** 'd2' inidates a 2-dimensional grid, and
 ** 'q9' indicates 9 velocities per grid cell.
 ** 'bgk' refers to the Bhatnagar-Gross-Krook collision step.
 **
 ** The 'speeds' in each cell are numbered as follows:
 **
 ** 6 2 5
 **  \|/
 ** 3-0-1
 **  /|\
 ** 7 4 8
 **
 ** A 2D grid:
 **
 **           cols
 **       --- --- ---
 **      | D | E | F |
 ** rows  --- --- ---
 **      | A | B | C |
 **       --- --- ---
 **
 ** 'unwrapped' in row major order to give a 1D array:
 **
 **  --- --- --- --- --- ---
 ** | A | B | C | D | E | F |
 **  --- --- --- --- --- ---
 **
 ** Grid indicies are:
 **
 **          ny
 **          ^       cols(ii)
 **          |  ----- ----- -----
 **          | | ... | ... | etc |
 **          |  ----- ----- -----
 ** rows(jj) | | 1,0 | 1,1 | 1,2 |
 **          |  ----- ----- -----
 **          | | 0,0 | 0,1 | 0,2 |
 **          |  ----- ----- -----
 **          ----------------------> nx
 **
 ** Note the names of the input parameter and obstacle files
 ** are passed on the command line, e.g.:
 **
 **   ./d2q9-bgk input.params obstacles.dat
 **
 ** Be sure to adjust the grid dimensions in the parameter file
 ** if you choose a different obstacle file.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <chrono>

#include <iostream>

#include "lbm.h"
#include <climits>
#include <cerrno>
#include <cstdint>
#include <vector>
#include <string>

/*
 ** function prototypes
 */

/* load params, allocate memory, load obstacles & initialise fluid particle densities */
int initialise(const char* paramfile, const char* obstaclefile,
    t_param* params, t_speed** cells_ptr, t_speed** tmp_cells_ptr,
    int** obstacles_ptr, float** av_vels_ptr);

/*
 ** The main calculation methods.
 ** timestep calls, in order, the functions:
 ** accelerate_flow(), propagate(), rebound() & collision()
 */
int write_values(const t_param params, t_speed* cells, int* obstacles, float* av_vels);

/* finalise, including freeing up allocated memory */
int finalise(t_speed* cells_ptr, t_speed* tmp_cells_ptr,
    int* obstacles_ptr, float* av_vels_ptr);

/* Sum all the densities in the grid.
 ** The total should remain constant from one timestep to the next. */
float total_density(const t_param params, t_speed* cells);

/* compute average velocity */
float av_velocity(const t_param params, t_speed* cells, int* obstacles);

/* calculate Reynolds number */
float calc_reynolds(const t_param params, t_speed* cells, int* obstacles);

/* utility functions */
void die(const char* message, const int line, const char* file);
void usage(const char* exe);


static void save_evidence(const char* directory,const char* name,const void* bytes,size_t size) {
  if(!directory) return;
  const std::string path=std::string(directory)+"/"+name;
  FILE* fp=fopen(path.c_str(),"wb");
  if(!fp) die("cannot open evidence file",__LINE__,__FILE__);
  const bool ok=fwrite(bytes,1,size,fp)==size;
  if(fclose(fp)!=0 || !ok) die("evidence write failed",__LINE__,__FILE__);
}
static int read_integer(FILE* fp,int* value) {
  char token[128];
  if(fscanf(fp,"%127s",token)!=1) return 0;
  errno=0;char* end=nullptr;long parsed=strtol(token,&end,10);
  if(errno || end==token || *end || parsed<INT_MIN || parsed>INT_MAX) return 0;
  *value=static_cast<int>(parsed);return 1;
}

int main(int argc, char* argv[])
{
  char*    paramfile = NULL;    /* input parameter file */
  char*    obstaclefile = NULL; /* input obstacle file */
  t_param  params;              /* struct to hold parameter values */
  t_speed* cells     = NULL;    /* grid containing fluid densities */
  t_speed* tmp_cells = NULL;    /* scratch space */
  int*     obstacles = NULL;/* grid indicating which cells are blocked */
  float*   av_vels   = NULL;    /* a record of the av. velocity computed for each timestep */

  /* parse the command line */
  if (argc != 3)
  {
    usage(argv[0]);
  }
  else
  {
    paramfile = argv[1];
    obstaclefile = argv[2];
  }

  /* initialise our data structures and load values from file */
  initialise(paramfile, obstaclefile, &params, &cells, 
      &tmp_cells, &obstacles, &av_vels);

  // declare host arrays
  unsigned int Ny = params.ny;
  unsigned int Nx = params.nx;
  unsigned int MaxIters = params.maxIters;

  float *speeds0 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds1 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds2 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds3 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds4 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds5 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds6 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds7 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *speeds8 = (float*) malloc (sizeof(float) * Ny*Nx);

  float *tmp_speeds0 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds1 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds2 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds3 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds4 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds5 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds6 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds7 = (float*) malloc (sizeof(float) * Ny*Nx);
  float *tmp_speeds8 = (float*) malloc (sizeof(float) * Ny*Nx);

  float *tot_up = (float*) malloc (sizeof(float) * (Ny/LOCALSIZEY) * (Nx/LOCALSIZEX) * MaxIters);
  int *tot_cellsp = (int*) malloc (sizeof(int) * (Ny/LOCALSIZEY) * (Nx/LOCALSIZEX) * MaxIters);

  if(!speeds0 || !speeds1 || !speeds2 || !speeds3 || !speeds4 || !speeds5 || !speeds6 || !speeds7 || !speeds8 ||
     !tmp_speeds0 || !tmp_speeds1 || !tmp_speeds2 || !tmp_speeds3 || !tmp_speeds4 || !tmp_speeds5 || !tmp_speeds6 || !tmp_speeds7 || !tmp_speeds8 || !tot_up || !tot_cellsp)
    die("speed/reduction allocation failed",__LINE__,__FILE__);

  // Init arrays
  /* loop over _all_ cells */
  for (int jj = 0; jj < Ny; jj++)
  {
    for (int ii = 0; ii < Nx; ii++)
    {
      speeds0[ii + jj*Nx] = cells[ii + jj*Nx].speeds[0];
      speeds1[ii + jj*Nx] = cells[ii + jj*Nx].speeds[1];
      speeds2[ii + jj*Nx] = cells[ii + jj*Nx].speeds[2];
      speeds3[ii + jj*Nx] = cells[ii + jj*Nx].speeds[3];
      speeds4[ii + jj*Nx] = cells[ii + jj*Nx].speeds[4];
      speeds5[ii + jj*Nx] = cells[ii + jj*Nx].speeds[5];
      speeds6[ii + jj*Nx] = cells[ii + jj*Nx].speeds[6];
      speeds7[ii + jj*Nx] = cells[ii + jj*Nx].speeds[7];
      speeds8[ii + jj*Nx] = cells[ii + jj*Nx].speeds[8];
    }
  }

  //parameters for kernel

  int teams = Nx / LOCALSIZEX * Ny / LOCALSIZEY;
  const char* evidence=getenv("D2Q9_EVIDENCE_DIR");
  const size_t count=static_cast<size_t>(Nx)*Ny;
  std::vector<int> selected;
  for(unsigned int step=1;step<=MaxIters;++step)
    if(step==1 || step==2 || step==999 || step==1000 || step==1001 || step==MaxIters/2 || step==MaxIters-1 || step==MaxIters) selected.push_back(step);
  std::vector<float> snapshots(evidence ? selected.size()*13*count:0);
  size_t selected_index=0;
  float* a[9]={speeds0,speeds1,speeds2,speeds3,speeds4,speeds5,speeds6,speeds7,speeds8};
  float* b[9]={tmp_speeds0,tmp_speeds1,tmp_speeds2,tmp_speeds3,tmp_speeds4,tmp_speeds5,tmp_speeds6,tmp_speeds7,tmp_speeds8};
  for(int q=0;q<9;++q) if(!a[q] || !b[q]) die("speed allocation failed",__LINE__,__FILE__);
  if(!tot_up || !tot_cellsp) die("reduction allocation failed",__LINE__,__FILE__);

  {
  std::chrono::steady_clock::time_point tic, toc;

  for (int tt = 0; tt < MaxIters; tt++) {
    if (tt == WARMUPS - 1) {
      tic = std::chrono::steady_clock::now();
    }
    a[0]=speeds0;a[1]=speeds1;a[2]=speeds2;a[3]=speeds3;a[4]=speeds4;a[5]=speeds5;a[6]=speeds6;a[7]=speeds7;a[8]=speeds8;
    b[0]=tmp_speeds0;b[1]=tmp_speeds1;b[2]=tmp_speeds2;b[3]=tmp_speeds3;b[4]=tmp_speeds4;b[5]=tmp_speeds5;b[6]=tmp_speeds6;b[7]=tmp_speeds7;b[8]=tmp_speeds8;
    const bool observe=evidence && selected_index<selected.size() && tt+1==selected[selected_index];
    lbm_step(params,a,b,obstacles,tot_up,tot_cellsp,tt,observe ? snapshots.data()+selected_index*13*count+9*count:nullptr);
    if(observe) {
      for(int q=0;q<9;++q) memcpy(snapshots.data()+selected_index*13*count+q*count,b[q],count*sizeof(float));
      ++selected_index;
    }

    float* speed_tmp = speeds0;
    speeds0 = tmp_speeds0;
    tmp_speeds0 = speed_tmp;

    speed_tmp = speeds1;
    speeds1 = tmp_speeds1;
    tmp_speeds1 = speed_tmp;

    speed_tmp = speeds2;
    speeds2 = tmp_speeds2;
    tmp_speeds2 = speed_tmp;

    speed_tmp = speeds3;
    speeds3 = tmp_speeds3;
    tmp_speeds3 = speed_tmp;

    speed_tmp = speeds4;
    speeds4 = tmp_speeds4;
    tmp_speeds4 = speed_tmp;

    speed_tmp = speeds5;
    speeds5 = tmp_speeds5;
    tmp_speeds5 = speed_tmp;

    speed_tmp = speeds6;
    speeds6 = tmp_speeds6;
    tmp_speeds6 = speed_tmp;

    speed_tmp = speeds7;
    speeds7 = tmp_speeds7;
    tmp_speeds7 = speed_tmp;

    speed_tmp = speeds8;
    speeds8 = tmp_speeds8;
    tmp_speeds8 = speed_tmp;
  }

  toc = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(toc - tic).count();
  printf("After warmup for %d iterations, ", WARMUPS);
  printf("average kernel execution time over %d iterations:\t\t\t%.6lf (us)\n",
         MaxIters - WARMUPS, time * 1e-3 / (MaxIters - WARMUPS));

  } // omp target 

  float tot_u = 0;
  int tot_cells = 0;
  for (int tt = 0; tt < MaxIters; tt++){
    tot_u = 0;
    tot_cells = 0;
    for(int i = 0; i < Nx/LOCALSIZEX*Ny/LOCALSIZEY; i++){
      tot_u += tot_up[i+tt*Nx/LOCALSIZEX*Ny/LOCALSIZEY];
      tot_cells += tot_cellsp[i+tt*Nx/LOCALSIZEX*Ny/LOCALSIZEY];
      //printf("%d %f %d\n", i, tot_u, tot_cells);
    }
    av_vels[tt] = tot_u/tot_cells;
  }

  if(evidence) {
    save_evidence(evidence,"initial.bin",cells,count*sizeof(t_speed));
    save_evidence(evidence,"obstacles.bin",obstacles,count*sizeof(int));
    save_evidence(evidence,"partial.bin",tot_up,static_cast<size_t>(teams)*MaxIters*sizeof(float));
    save_evidence(evidence,"counts.bin",tot_cellsp,static_cast<size_t>(teams)*MaxIters*sizeof(int));
    save_evidence(evidence,"averages.bin",av_vels,MaxIters*sizeof(float));
    for(size_t s=0;s<selected.size();++s) {
      const std::string name="stage-"+std::to_string(selected[s])+".bin";
      save_evidence(evidence,name.c_str(),snapshots.data()+s*13*count,13*count*sizeof(float));
    }
    const std::string metadata="{\"nx\":"+std::to_string(Nx)+",\"ny\":"+std::to_string(Ny)+",\"steps\":"+std::to_string(MaxIters)+",\"teams\":"+std::to_string(teams)+",\"lanes\":128,\"selected_count\":"+std::to_string(selected.size())+"}\n";
    save_evidence(evidence,"counts.json",metadata.data(),metadata.size());
  }

  // put answers back into cells
  for (int jj = 0; jj < Ny; jj++)
  {
    for (int ii = 0; ii < Nx; ii++)
    {
      cells[ii + jj*Nx].speeds[0] = speeds0[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[1] = speeds1[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[2] = speeds2[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[3] = speeds3[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[4] = speeds4[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[5] = speeds5[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[6] = speeds6[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[7] = speeds7[ii + jj*Nx];
      cells[ii + jj*Nx].speeds[8] = speeds8[ii + jj*Nx];
    }
  }

  /* write final values and free memory */
  printf("==done==\n");
  printf("Reynolds number:\t\t%.12E\n", calc_reynolds(params, cells, obstacles));
  write_values(params, cells, obstacles, av_vels);
  save_evidence(evidence,"final.bin",cells,count*sizeof(t_speed));
  finalise(cells, tmp_cells, obstacles, av_vels);

  free(speeds0);
  free(speeds1);
  free(speeds2);
  free(speeds3);
  free(speeds4);
  free(speeds5);
  free(speeds6);
  free(speeds7);
  free(speeds8);
  free(tmp_speeds0);
  free(tmp_speeds1);
  free(tmp_speeds2);
  free(tmp_speeds3);
  free(tmp_speeds4);
  free(tmp_speeds5);
  free(tmp_speeds6);
  free(tmp_speeds7);
  free(tmp_speeds8);
  free(tot_up);
  free(tot_cellsp);

  return EXIT_SUCCESS;
}

float av_velocity(const t_param params, t_speed* cells, int* obstacles)
{
  int    tot_cells = 0;  /* no. of cells used in calculation */
  float tot_u;          /* accumulated magnitudes of velocity for each cell */

  /* initialise */
  tot_u = 0.f;

  /* loop over all non-blocked cells */
  for (int jj = 0; jj < params.ny; jj++)
  {
    for (int ii = 0; ii < params.nx; ii++)
    {
      /* ignore occupied cells */
      if (!obstacles[ii + jj*params.nx])
      {
        /* local density total */
        float local_density = 0.f;

        for (int kk = 0; kk < NSPEEDS; kk++)
        {
          local_density += cells[ii + jj*params.nx].speeds[kk];
        }

        /* x-component of velocity */
        float u_x = (cells[ii + jj*params.nx].speeds[1]
            + cells[ii + jj*params.nx].speeds[5]
            + cells[ii + jj*params.nx].speeds[8]
            - (cells[ii + jj*params.nx].speeds[3]
              + cells[ii + jj*params.nx].speeds[6]
              + cells[ii + jj*params.nx].speeds[7]))
          / local_density;
        /* compute y velocity component */
        float u_y = (cells[ii + jj*params.nx].speeds[2]
            + cells[ii + jj*params.nx].speeds[5]
            + cells[ii + jj*params.nx].speeds[6]
            - (cells[ii + jj*params.nx].speeds[4]
              + cells[ii + jj*params.nx].speeds[7]
              + cells[ii + jj*params.nx].speeds[8]))
          / local_density;
        /* accumulate the norm of x- and y- velocity components */
        tot_u += sqrtf((u_x * u_x) + (u_y * u_y));
        /* increase counter of inspected cells */
        ++tot_cells;
      }
    }
  }

  return tot_u / (float)tot_cells;
}

int initialise(const char* paramfile, const char* obstaclefile,
    t_param* params, t_speed** cells_ptr, t_speed** tmp_cells_ptr,
    int** obstacles_ptr, float** av_vels_ptr){
  char   message[1024];  /* message buffer */
  FILE*  fp;             /* file pointer */
  int    xx, yy;         /* generic array indices */
  int    blocked;        /* indicates whether a cell is blocked by an obstacle */
  int    retval;         /* to hold return value for checking */

  /* open the parameter file */
  fp = fopen(paramfile, "r");

  if (fp == NULL)
  {
    sprintf(message, "could not open input parameter file: %s", paramfile);
    die(message, __LINE__, __FILE__);
  }
  /* read in the parameter values */
  retval = read_integer(fp, &(params->nx));

  if (retval != 1) die("could not read param file: nx", __LINE__, __FILE__);

  retval = read_integer(fp, &(params->ny));

  if (retval != 1) die("could not read param file: ny", __LINE__, __FILE__);

  retval = read_integer(fp, &(params->maxIters));

  if (retval != 1) die("could not read param file: maxIters", __LINE__, __FILE__);

  retval = read_integer(fp, &(params->reynolds_dim));

  if (retval != 1) die("could not read param file: reynolds_dim", __LINE__, __FILE__);

  retval = fscanf(fp, "%f\n", &(params->density));

  if (retval != 1) die("could not read param file: density", __LINE__, __FILE__);

  retval = fscanf(fp, "%f\n", &(params->accel));

  if (retval != 1) die("could not read param file: accel", __LINE__, __FILE__);

  retval = fscanf(fp, "%f\n", &(params->omega));

  if (retval != 1) die("could not read param file: omega", __LINE__, __FILE__);

  /* and close up the file */
  fclose(fp);


  if(params->nx<=0 || params->ny<2 || params->nx%128 || params->nx>params->ny ||
     params->maxIters<=WARMUPS || params->reynolds_dim<=0 ||
     !isfinite(params->density) || params->density<=0 ||
     !isfinite(params->accel) || params->accel<0 ||
     !isfinite(params->omega) || params->omega<=0 || params->omega>=2 ||
     !isfinite(params->density*params->accel) ||
     int64_t(params->nx)*params->ny>INT_MAX ||
     int64_t(params->nx/128)*params->ny*params->maxIters>INT_MAX)
    die("invalid original shape/FP/timing/index/output domain",__LINE__,__FILE__);

  /*
   ** allocate memory.
   **
   ** remember C is pass-by-value, so we need to
   ** pass pointers into the initialise function.
   **
   ** nb we are allocating a 1D array, so that the
   ** memory will be contiguous.  We still want to
   ** index this memory as if it were a (row major
   ** ordered) 2D array, however.  We will perform
   ** some arithmetic using the row and column
   ** coordinates, inside the square brackets, when
   ** we want to access elements of this array.
   **
   ** note also that we are using a structure to
   ** hold an array of 'speeds'.  We will allocate
   ** a 1D array of these structs.
   */

  /* main grid */
  *cells_ptr = (t_speed*)malloc(sizeof(t_speed) * (params->ny * params->nx));

  if (*cells_ptr == NULL) die("cannot allocate memory for cells", __LINE__, __FILE__);

  /* 'helper' grid, used as scratch space */
  *tmp_cells_ptr = (t_speed*)malloc(sizeof(t_speed) * (params->ny * params->nx));

  if (*tmp_cells_ptr == NULL) die("cannot allocate memory for tmp_cells", __LINE__, __FILE__);

  /* the map of obstacles */
  *obstacles_ptr = (int*) malloc (sizeof(int) * params->ny * params->nx);

  if (*obstacles_ptr == NULL) die("cannot allocate column memory for obstacles", __LINE__, __FILE__);

  /* initialise densities */
  float w0 = params->density * 4.f / 9.f;
  float w1 = params->density      / 9.f;
  float w2 = params->density      / 36.f;

  for (int jj = 0; jj < params->ny; jj++)
  {
    for (int ii = 0; ii < params->nx; ii++)
    {
      /* centre */
      (*cells_ptr)[ii + jj*params->nx].speeds[0] = w0;
      /* axis directions */
      (*cells_ptr)[ii + jj*params->nx].speeds[1] = w1;
      (*cells_ptr)[ii + jj*params->nx].speeds[2] = w1;
      (*cells_ptr)[ii + jj*params->nx].speeds[3] = w1;
      (*cells_ptr)[ii + jj*params->nx].speeds[4] = w1;
      /* diagonals */
      (*cells_ptr)[ii + jj*params->nx].speeds[5] = w2;
      (*cells_ptr)[ii + jj*params->nx].speeds[6] = w2;
      (*cells_ptr)[ii + jj*params->nx].speeds[7] = w2;
      (*cells_ptr)[ii + jj*params->nx].speeds[8] = w2;
    }
  }

  /* first set all cells in obstacle array to zero */
  for (int jj = 0; jj < params->ny; jj++)
  {
    for (int ii = 0; ii < params->nx; ii++)
    {
      (*obstacles_ptr)[ii + jj*params->nx] = 0;
    }
  }

  /* open the obstacle data file */
  fp = fopen(obstaclefile, "r");

  if (fp == NULL)
  {
    sprintf(message, "could not open input obstacles file: %s", obstaclefile);
    die(message, __LINE__, __FILE__);
  }

  /* read-in the blocked cells list */
  while ((retval = fscanf(fp, "%d %d %d\n", &xx, &yy, &blocked)) != EOF)
  {
    /* some checks */
    if (retval != 3) die("expected 3 values per line in obstacle file", __LINE__, __FILE__);

    if (xx < 0 || xx > params->nx - 1) die("obstacle x-coord out of range", __LINE__, __FILE__);

    if (yy < 0 || yy > params->ny - 1) die("obstacle y-coord out of range", __LINE__, __FILE__);

    if (blocked != 1) die("obstacle blocked value should be 1", __LINE__, __FILE__);

    /* assign to array */
    (*obstacles_ptr)[xx + yy*params->nx] = blocked;
  }

  /* and close the file */
  fclose(fp);

  /*
   ** allocate space to hold a record of the avarage velocities computed
   ** at each timestep
   */
  int free_cells=0;
  for(int i=0;i<params->nx*params->ny;++i) free_cells+=!(*obstacles_ptr)[i];
  if(!free_cells) die("all cells blocked: undefined mean velocity",__LINE__,__FILE__);
  *av_vels_ptr = (float*)malloc(sizeof(float) * params->maxIters);
  if(!*av_vels_ptr) die("cannot allocate average velocity history",__LINE__,__FILE__);

  return EXIT_SUCCESS;
}

int finalise(t_speed* cells_ptr, t_speed* tmp_cells_ptr,
    int* obstacles_ptr, float* av_vels_ptr)
{
  /*
   ** free up allocated memory
   */
  free(cells_ptr);
  free(tmp_cells_ptr);
  free(obstacles_ptr);
  free(av_vels_ptr);

  return EXIT_SUCCESS;
}


float calc_reynolds(const t_param params, t_speed* cells, int* obstacles)
{
  const float viscosity = 1.f / 6.f * (2.f / params.omega - 1.f);

  return av_velocity(params, cells, obstacles) * params.reynolds_dim / viscosity;
}

float total_density(const t_param params, t_speed* cells)
{
  float total = 0.f;  /* accumulator */

  for (int jj = 0; jj < params.ny; jj++)
  {
    for (int ii = 0; ii < params.nx; ii++)
    {
      for (int kk = 0; kk < NSPEEDS; kk++)
      {
        total += cells[ii + jj*params.nx].speeds[kk];
      }
    }
  }

  return total;
}

int write_values(const t_param params, t_speed* cells, int* obstacles, float* av_vels)
{
  FILE* fp;                     /* file pointer */
  const float c_sq = 1.f / 3.f; /* sq. of speed of sound */
  float local_density;         /* per grid cell sum of densities */
  float pressure;              /* fluid pressure in grid cell */
  float u_x;                   /* x-component of velocity in grid cell */
  float u_y;                   /* y-component of velocity in grid cell */
  float u;                     /* norm--root of summed squares--of u_x and u_y */

  fp = fopen(FINALSTATEFILE, "w");

  if (fp == NULL)
  {
    die("could not open file output file", __LINE__, __FILE__);
  }

  for (int jj = 0; jj < params.ny; jj++)
  {
    for (int ii = 0; ii < params.nx; ii++)
    {
      /* an occupied cell */
      if (obstacles[ii + jj*params.nx])
      {
        u_x = u_y = u = 0.f;
        pressure = params.density * c_sq;
      }
      /* no obstacle */
      else
      {
        local_density = 0.f;

        for (int kk = 0; kk < NSPEEDS; kk++)
        {
          local_density += cells[ii + jj*params.nx].speeds[kk];
        }

        /* compute x velocity component */
        u_x = (cells[ii + jj*params.nx].speeds[1]
            + cells[ii + jj*params.nx].speeds[5]
            + cells[ii + jj*params.nx].speeds[8]
            - (cells[ii + jj*params.nx].speeds[3]
              + cells[ii + jj*params.nx].speeds[6]
              + cells[ii + jj*params.nx].speeds[7]))
          / local_density;
        /* compute y velocity component */
        u_y = (cells[ii + jj*params.nx].speeds[2]
            + cells[ii + jj*params.nx].speeds[5]
            + cells[ii + jj*params.nx].speeds[6]
            - (cells[ii + jj*params.nx].speeds[4]
              + cells[ii + jj*params.nx].speeds[7]
              + cells[ii + jj*params.nx].speeds[8]))
          / local_density;
        /* compute norm of velocity */
        u = sqrtf((u_x * u_x) + (u_y * u_y));
        /* compute pressure */
        pressure = local_density * c_sq;
      }

      /* write to file */
      fprintf(fp, "%d %d %.12E %.12E %.12E %.12E %d\n", ii, jj, u_x, u_y, u, pressure, obstacles[ii * params.nx + jj]);
    }
  }

  fclose(fp);

  fp = fopen(AVVELSFILE, "w");

  if (fp == NULL)
  {
    die("could not open file output file", __LINE__, __FILE__);
  }

  for (int ii = 0; ii < params.maxIters; ii++)
  {
    fprintf(fp, "%d:\t%.12E\n", ii, av_vels[ii]);
  }

  fclose(fp);

  return EXIT_SUCCESS;
}

void die(const char* message, const int line, const char* file)
{
  fprintf(stderr, "Error at line %d of file %s:\n", line, file);
  fprintf(stderr, "%s\n", message);
  fflush(stderr);
  exit(EXIT_FAILURE);
}

void usage(const char* exe)
{
  fprintf(stderr, "Usage: %s <paramfile> <obstaclefile>\n", exe);
  exit(EXIT_FAILURE);
}
