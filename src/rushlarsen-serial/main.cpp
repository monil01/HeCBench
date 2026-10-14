#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cmath>
#include <cerrno>
#include <climits>
#include "utils.h"
#include "kernels.cpp"

int main(int argc, char *argv[])
{
  double t_start = 0;
  double dt = 0.02E-3;

  int num_timesteps = 1000000;
  int num_nodes = 1; 

  if (argc != 1 && argc != 3) {
    fprintf(stderr,"Usage: %s [time steps nodes]\n",argv[0]); return 1;
  }
  if (argc == 3) {
    char *end = nullptr;
    errno = 0;
    long parsed = strtol(argv[1],&end,10);
    if(errno || end==argv[1] || *end || parsed<=0 || parsed>INT_MAX) return 1;
    num_timesteps = int(parsed);
    printf("num_timesteps set to %d\n", num_timesteps);

    errno = 0; parsed = strtol(argv[2],&end,10);
    if(errno || end==argv[2] || *end || parsed<=0 || parsed>INT_MAX) return 1;
    num_nodes = int(parsed);
    printf("num_nodes set to %d\n", num_nodes);

    if(num_timesteps <= 0 || num_nodes <= 0)
      exit(EXIT_FAILURE);
  }

  unsigned int num_states = NUM_STATES;
  size_t total_num_states = size_t(num_nodes) * num_states;
  size_t states_size = total_num_states * sizeof(double);
  double *states = (double*) malloc(states_size);
  if (!states) return 1;
  init_state_values(states, num_nodes);

  double *states2 = (double*) malloc(states_size);
  if (!states2) { free(states); return 1; }
  memcpy(states2, states, states_size);

  unsigned int num_parameters = NUM_PARAMS;
  size_t total_num_parameters = size_t(num_nodes) * num_parameters;
  size_t parameters_size = total_num_parameters * sizeof(double);
  double *parameters = (double*) malloc(parameters_size);
  if (!parameters) { free(states); free(states2); return 1; }
  init_parameters_values(parameters, num_nodes);

  double t = t_start;

  struct timespec timestamp_start, timestamp_now;
  double time_elapsed;

  printf("Host: Rush Larsen (exp integrator on all gates)\n");
  for (int it = 0; it < num_timesteps; it++) {
    forward_rush_larsen(states, t, dt, parameters, num_nodes);
    t += dt;
  }

  printf("Serial: Rush Larsen (exp integrator on all gates)\n");

  {
    // All nodes run the same kernel
    t = t_start;
  
    clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp_start);
  
    for (int it = 0; it < num_timesteps; it++) {
      k_forward_rush_larsen(states2, t, dt, parameters, num_nodes); 
      t += dt;
    }
  
    clock_gettime(CLOCK_MONOTONIC_RAW, &timestamp_now);
    time_elapsed = timestamp_now.tv_sec - timestamp_start.tv_sec + 1E-9 * (timestamp_now.tv_nsec - timestamp_start.tv_nsec);
    printf("Serial: computed %d time steps in %g s. Time steps per second: %g\n\n",
        num_timesteps, time_elapsed, num_timesteps/time_elapsed);
  }

  double rmse = 0.0;
  bool valid = true;
  for (size_t i = 0; i < total_num_states; i++) {
    valid = valid && std::isfinite(states[i]) && std::isfinite(states2[i]) &&
      std::fabs(states2[i]-states[i]) <= 1e-3*std::fmax(1.0,std::fabs(states[i]));
    rmse += (states2[i] - states[i]) * (states2[i] - states[i]);
#ifdef VERBOSE
    printf("state[%d] = %lf\n", i, states[i]);
#endif
  }
  printf("RMSE = %lf\n", sqrt(rmse / (total_num_states)));
 
  free(states);
  free(states2);
  free(parameters);

  if (!valid) fprintf(stderr,"FAIL: nonfinite or inaccurate state\n");
  return valid ? 0 : 1;
}
