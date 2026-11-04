#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "constants.h"
#include "grid.h"
#include "pml.h"
#include "data_setup.h"

void init_coef(float dx, float *__restrict__ coefx)
{
  float dx2 = dx*dx;
  coefx[0] = -205.f/72.f/dx2;
  coefx[1] = 8.f/5.f/dx2;
  coefx[2] = -1.f/5.f/dx2;
  coefx[3] = 8.f/315.f/dx2;
  coefx[4] = -1.f/560.f/dx2;
}

float compute_dt_sch(const float *coefx, const float *coefy, const float *coefz)
{

  float ftmp = 0.f;
  ftmp += fabsf(coefx[0]) + fabsf(coefy[0]) + fabsf(coefz[0]);
  for (uint i = 1; i < 5; i++) {
    ftmp += 2.f*fabsf(coefx[i]);
    ftmp += 2.f*fabsf(coefy[i]);
    ftmp += 2.f*fabsf(coefz[i]);
  }
  return 2.f*cfl/(sqrtf(ftmp)*vmax);
}

void gaussian_source(uint nt, float dt, float *__restrict__ source)
{
  const float sigma = 0.6f*_fmax;
  const float tau = 1.0f;
  const float scale = 8.0f;

  for (uint it = 1; it <= nt; ++it) {
    float t = dt*(it-1);
    source[it-1] = -2.f*scale*sigma
      *(sigma-2.f*sigma*scale*POW2(sigma*t-tau))
      *expf(-scale*POW2(sigma*t-tau));
  }
}

void write_io(struct grid_t grid, const float *u, uint istep)
{
    char filename_buf[32];
    snprintf(filename_buf, sizeof(filename_buf), "snapshot.it%u.n%llu.raw", istep, grid.nz);
    FILE *snapshot_file = fopen(filename_buf, "wb");
    if (!snapshot_file) { perror("snapshot"); exit(1); }
    for (llint i = 0; i < grid.nx; ++i) {
        for (llint j = 0; j < grid.ny; ++j) {
            if (fwrite(&u[IDX3_grid(i,j,0,grid)], sizeof(float), grid.nz, snapshot_file) != size_t(grid.nz)) {
                perror("snapshot write"); fclose(snapshot_file); exit(1);
            }
        }
    }
    /* Clean up */
    if (fclose(snapshot_file)) { perror("snapshot close"); exit(1); }
}


#include <cerrno>
#include <climits>
#include <exception>
#include <limits>
static llint integer(const char *s) {
  char *e=nullptr;errno=0;llint value=strtoll(s,&e,10);
  if(errno||e==s||*e||value<=0) {fprintf(stderr,"Invalid positive integer\n");exit(1);}
  return value;
}
int main(int argc,char **argv) {
  llint n=100,tsx=10;uint steps=1,iters=1;bool warm=false,io=false;
  if(argc==1) printf("Usage:\n ./main --grid N --nsteps M --finalio\nUsing default values, no IO.\n\n");
  for(int a=1;a<argc;++a) {
    if(!strcmp(argv[a],"--warm-up")) {warm=true;puts("warm up iteration is enabled");}
    else if(!strcmp(argv[a],"--finalio")) {io=true;puts("writing final wavefile is enabled");}
    else {
      const char *option=argv[a];if(++a>=argc)return 1;llint value=integer(argv[a]);
      if(!strcmp(option,"--grid"))n=value;
      else if(!strcmp(option,"--tsize")) {tsx=value;printf("tsx, tsy = %lld, %lld\n",tsx,tsx);}
      else if(!strcmp(option,"--nsteps")) {if(value>UINT_MAX-1)return 1;steps=uint(value);printf("nsteps = %u\n",steps);}
      else if(!strcmp(option,"--niters")) {if(value>UINT_MAX-1)return 1;iters=uint(value);printf("niters = %u\n",iters);}
      else {fprintf(stderr,"Unknown option %s\n",option);return 1;}
    }
  }
  // Smaller grids overlap fixed27-cell PML regions and have invalid CUDA launches.
  if(n<55||n>10000) {fprintf(stderr,"Grid must be55..10000\n");return 1;}
  double total_kernel=0,total_modeling=0;
  for(uint iteration=0;iteration<iters+uint(warm);++iteration) {
    grid_t grid=init_grid(n,n,n,tsx,tsx);
    printf("grid = %lld %lld %lld\n",n,n,n);
    float *u=allocateHostGrid(grid),*v=allocateHostGrid(grid),*phi=allocateHostGrid(grid),
          *eta=allocateHostGrid(grid),*vp=allocateHostGrid(grid);
    if(!u||!v||!phi||!eta||!vp) return 1;
    float *source=static_cast<float*>(calloc(size_t(steps)+1,sizeof(float)));
    if(!source)return 1;
    float cx[5],cy[5],cz[5];init_coef(grid.dx,cx);init_coef(grid.dy,cy);init_coef(grid.dz,cz);
    float dt=compute_dt_sch(cx,cy,cz),vpall=POW2(2000.f*dt);
    for(llint i=0;i<n;++i)for(llint j=0;j<n;++j)for(llint k=0;k<n;++k)
      vp[IDX3_grid(i,j,k,grid)]=vpall;
    // Injection consumes source[1..steps]. Generate the same analytic waveform
    // through that final index; the original CUDA allocation omitted this sample.
    gaussian_source(steps+1,dt,source);init_eta(grid,dt,eta);
    target_init(grid,steps,u,v,phi,eta,cx,cy,cz,vp,source);
    timespec begin,end;clock_gettime(CLOCK_MONOTONIC,&begin);double kernel=0;
    try {
      target(steps,&kernel,grid,n/2,n/2,n/2,1.f/(4.f*POW2(grid.dx)),
        1.f/(4.f*POW2(grid.dy)),1.f/(4.f*POW2(grid.dz)),cx,cy,cz,u,v,vp,phi,eta,source);
    } catch(const std::exception&error) {fprintf(stderr,"%s\n",error.what());return 1;}
    clock_gettime(CLOCK_MONOTONIC,&end);
    if(!(warm&&iteration==0)) {total_kernel+=kernel;total_modeling+=(end.tv_sec-begin.tv_sec)+double(end.tv_nsec-begin.tv_nsec)/1e9;}
    float minimum,maximum;find_min_max_u(grid,u,&minimum,&maximum);
    if(!std::isfinite(minimum)||!std::isfinite(maximum))return 2;
    printf("Checksum: min_u,  max_u = %f, %f\n",minimum,maximum);
    if(io)write_io(grid,u,steps);
    target_finalize(grid,steps,u,v,phi,eta,cx,cy,cz,vp,source);
    freeHostGrid(u,grid);freeHostGrid(v,grid);freeHostGrid(phi,grid);freeHostGrid(eta,grid);freeHostGrid(vp,grid);free(source);
  }
  printf("Average kernel time per iteration: %g s\n",total_kernel/iters);
  printf("Average modeling time per iteration: %g s\n",total_modeling/iters);
  return 0;
}
