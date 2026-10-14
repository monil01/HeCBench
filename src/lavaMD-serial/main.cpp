#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include "./util/num/num.h"
#include "main.h"
#include "forces.h"
#include <errno.h>
#include <limits.h>

int main(int argc, char *argv [])
{
  // counters
  long i;

  // system memory
  par_str par_cpu;
  dim_str dim_cpu;
  box_str* box_cpu;
  FOUR_VECTOR* rv_cpu;
  fp* qv_cpu;
  FOUR_VECTOR* fv_cpu;

  printf("WG size of kernel = %d \n", NUMBER_THREADS);

  // assing default values
  dim_cpu.arch_arg = 0;
  dim_cpu.cores_arg = 1;
  dim_cpu.boxes1d_arg = 1;

  // go through arguments
  if(argc==3){
    for(dim_cpu.cur_arg=1; dim_cpu.cur_arg<argc; dim_cpu.cur_arg++){
      // check if -boxes1d
      if(strcmp(argv[dim_cpu.cur_arg], "-boxes1d")==0){
        // check if value provided
        if(argc>=dim_cpu.cur_arg+1){
          // check if value is a number
          if(isInteger(argv[dim_cpu.cur_arg+1])==1){
            char *end;
            errno = 0;
            long value = strtol(argv[dim_cpu.cur_arg+1], &end, 10);
            if (errno || *end || value > INT_MAX) {
              printf("ERROR: Wrong value to -boxes1d argument, integer overflow\n");
              return 1;
            }
            dim_cpu.boxes1d_arg = (int)value;
            if(dim_cpu.boxes1d_arg<=0){
              printf("ERROR: Wrong value to -boxes1d argument, cannot be <=0\n");
              return 0;
            }
            dim_cpu.cur_arg = dim_cpu.cur_arg+1;
          }
          // value is not a number
          else{
            printf("ERROR: Value to -boxes1d argument in not a number\n");
            return 0;
          }
        }
        // value not provided
        else{
          printf("ERROR: Missing value to -boxes1d argument\n");
          return 0;
        }
      }
      // unknown
      else{
        printf("ERROR: Unknown argument\n");
        return 0;
      }
    }
    // Print configuration
    printf("Configuration used: arch = %d, cores = %d, boxes1d = %d\n", dim_cpu.arch_arg, dim_cpu.cores_arg, dim_cpu.boxes1d_arg);
  }
  else{
    printf("Provide boxes1d argument, example: -boxes1d 16");
    return 0;
  }

  par_cpu.alpha = 0.5;

  // Source kernels use signed-int offsets. Guard all products before allocation.
  long side = dim_cpu.boxes1d_arg;
  if (side > INT_MAX / side || side * side > (INT_MAX / NUMBER_PAR_PER_BOX) / side) {
    printf("ERROR: Wrong value to -boxes1d argument, particle index overflow\n");
    return 1;
  }

  // total number of boxes
  dim_cpu.number_boxes = side * side * side; // 8*8*8=512

  // how many particles space has in each direction
  dim_cpu.space_elem = dim_cpu.number_boxes * NUMBER_PAR_PER_BOX;              //512*100=51,200
  dim_cpu.space_mem = dim_cpu.space_elem * sizeof(FOUR_VECTOR);
  dim_cpu.space_mem2 = dim_cpu.space_elem * sizeof(fp);

  // box array
  dim_cpu.box_mem = dim_cpu.number_boxes * sizeof(box_str);

  // allocate boxes
  box_cpu = (box_str*)malloc(dim_cpu.box_mem);

  if (!box_cpu) { fprintf(stderr, "ERROR: box allocation failed\n"); return 1; }
  initialize_boxes(dim_cpu.boxes1d_arg, box_cpu);

  //====================================================================================================100
  //  PARAMETERS, DISTANCE, CHARGE AND FORCE
  //====================================================================================================100

  rv_cpu = (FOUR_VECTOR*)malloc(dim_cpu.space_mem);
  qv_cpu = (fp*)malloc(dim_cpu.space_mem2);
  fv_cpu = (FOUR_VECTOR*)malloc(dim_cpu.space_mem);
  if (!rv_cpu || !qv_cpu || !fv_cpu) {
    fprintf(stderr, "ERROR: particle allocation failed\n");
    free(rv_cpu); free(qv_cpu); free(fv_cpu); free(box_cpu); return 1;
  }
  initialize_particles(dim_cpu.space_elem, rv_cpu, qv_cpu, fv_cpu);

  auto start = std::chrono::steady_clock::now();
  auto kstart = std::chrono::steady_clock::now();
  compute_forces(dim_cpu.number_boxes, box_cpu, rv_cpu, qv_cpu, fv_cpu, par_cpu.alpha);
  auto kend = std::chrono::steady_clock::now();

  auto end = std::chrono::steady_clock::now();
  auto ktime = std::chrono::duration_cast<std::chrono::nanoseconds>(kend - kstart).count();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Device offloading time:\n"); 
  printf("%.12f s\n", time * 1e-9);

  printf("Kernel execution time:\n"); 
  printf("%.12f s\n", ktime * 1e-9);

#ifdef DEBUG
  long offset = dim_cpu.space_elem >= 405 ? 395 : 0;
  for(int g=0; g<10 && offset+g<dim_cpu.space_elem; g++){
    printf("g=%d %f, %f, %f, %f\n", \
        g, fv_cpu[offset+g].v, fv_cpu[offset+g].x, fv_cpu[offset+g].y, fv_cpu[offset+g].z);
  }
#endif

  // dump results
#ifdef OUTPUT
  FILE *fptr;
  fptr = fopen("result.txt", "w");
  if (!fptr) {
    perror("result.txt");
    free(rv_cpu); free(qv_cpu); free(fv_cpu); free(box_cpu); return 1;
  }  
  for(i=0; i<dim_cpu.space_elem; i=i+1){
    fprintf(fptr, "%f, %f, %f, %f\n", fv_cpu[i].v, fv_cpu[i].x, fv_cpu[i].y, fv_cpu[i].z);
  }
  fclose(fptr);
#endif         

  free(rv_cpu);
  free(qv_cpu);
  free(fv_cpu);
  free(box_cpu);

  return 0;
}

