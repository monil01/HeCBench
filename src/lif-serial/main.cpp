#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <algorithm>
#include <chrono>
#include <vector>
#include <cerrno>
#include <climits>
#include <cstdint>
#include "reference.h"

#include "kernels.h"
#include "state_io.h"

static int positiveInt(const char *text) {
  errno=0; char *end=nullptr; long value=strtol(text,&end,10);
  return errno || end==text || *end || value<=0 || value>INT_MAX ? 0 : static_cast<int>(value);
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: %s <neurons per item> <num_items> <num_steps>\n", argv[0]);
    return 1;
  }
  const int neurons_per_item = positiveInt(argv[1]);
  const int num_items = positiveInt(argv[2]);
  const int num_steps = positiveInt(argv[3]);
  if(!neurons_per_item || !num_items || !num_steps ||
     static_cast<size_t>(neurons_per_item)>SIZE_MAX/static_cast<size_t>(num_items)/sizeof(float)) {
    fprintf(stderr,"Positive dimensions/steps and safe allocation sizes required\n"); return 1;
  }

  const size_t num_neurons = (size_t)neurons_per_item * num_items;
  const size_t neurons_size = num_neurons * sizeof(float);
  const size_t items_size = num_items * sizeof(float);
  const size_t neurons_per_item_size = neurons_per_item * sizeof(float);

  float dt = 0.1;    // time step
  float tau_rc = 10; // membrane time constant
  float tau_ref = 2; // refactory time

  float* encode_result = (float*) malloc (items_size);
  float* bias = (float*) malloc (neurons_per_item_size);
  float* gain = (float*) malloc (neurons_per_item_size);

  // test
  float* voltage = (float*) malloc (neurons_size);
  float* reftime = (float*) malloc (neurons_size);
  float* spikes = (float*) malloc (neurons_size);;

  // expected
  float* voltage_host = (float*) malloc (neurons_size);
  float* reftime_host = (float*) malloc (neurons_size);
  float* spikes_host = (float*) malloc (neurons_size);;
  if(!encode_result || !bias || !gain || !voltage || !reftime || !spikes ||
     !voltage_host || !reftime_host || !spikes_host) {
    fprintf(stderr,"Allocation failed\n");
    free(encode_result); free(bias); free(gain); free(voltage); free(reftime);
    free(spikes); free(voltage_host); free(reftime_host); free(spikes_host); return 1;
  }

  srand(123);
  for (int i = 0; i < num_items; i++) {
    encode_result[i] = rand() / (float)RAND_MAX;
  }
  for (size_t i = 0; i < num_neurons; i++) {
    voltage_host[i] = voltage[i] = 1.f + rand() / (float)RAND_MAX;
    reftime_host[i] = reftime[i] = rand() % 5 / 10.f;
  }
  for (int i = 0; i < neurons_per_item; i++) {
    bias[i] = rand() / (float)RAND_MAX;
    gain[i] = rand() / (float)RAND_MAX + 0.5f;
  }

  const int shape[]={neurons_per_item,num_items,num_steps};
  const float params[]={dt,tau_rc,tau_ref};
  saveState("shape.i32",shape,sizeof(shape)); saveState("params.f32",params,sizeof(params));
  saveState("encode.f32",encode_result,items_size);
  saveState("bias.f32",bias,neurons_per_item_size); saveState("gain.f32",gain,neurons_per_item_size);
  saveState("initial-voltage.f32",voltage,neurons_size); saveState("initial-reftime.f32",reftime,neurons_size);

  {
    auto start = std::chrono::steady_clock::now();

    for(int step = 0; step < num_steps; step++) {
      test(num_neurons,
           neurons_per_item,
           dt,
           encode_result,
           voltage,
           reftime,
           tau_rc,
           tau_ref,
           bias,
           gain,
           spikes);
    }

    auto end = std::chrono::steady_clock::now();
    auto elapsed_time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", (elapsed_time * 1e-3) / num_steps);
  }

  saveState("voltage.f32",voltage,neurons_size); saveState("reftime.f32",reftime,neurons_size);
  saveState("spikes.f32",spikes,neurons_size);

  for(int step = 0; step < num_steps; step++) {
    reference(num_neurons,
        neurons_per_item,
        dt,
        encode_result,
        voltage_host,
        reftime_host,
        tau_rc,
        tau_ref,
        bias,
        gain,
        spikes_host);
  }

  size_t num_spikes = 0, num_spikes_host = 0;
  saveState("source-voltage.f32",voltage_host,neurons_size);
  saveState("source-reftime.f32",reftime_host,neurons_size);
  saveState("source-spikes.f32",spikes_host,neurons_size);
  std::vector<float> reftime_on_spike, reftime_on_spike_host;
  for (size_t i = 0; i < num_neurons; i++) {
    if (spikes[i] == 1.f / dt) {
      num_spikes++;
      reftime_on_spike.push_back(reftime[i]);
    }
    if (spikes_host[i] == 1.f / dt) {
      num_spikes_host++;
      reftime_on_spike_host.push_back(reftime_host[i]);
    }
  }
  // spikes may occur at slightly different time steps due to
  // numerical differences on host and device
  printf("Number of spikes on host and device: %zu %zu\n", num_spikes_host, num_spikes);
  num_spikes = std::min(num_spikes, num_spikes_host);
  bool ok = true;
  for (size_t i = 0; i < num_spikes; i++) {
    if (fabsf(reftime_on_spike[i] - reftime_on_spike_host[i]) > 0.1f) {
      printf("%f %f\n", reftime_on_spike[i], reftime_on_spike_host[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(encode_result);
  free(voltage);
  free(voltage_host);
  free(reftime);
  free(reftime_host);
  free(bias);
  free(gain);
  free(spikes);
  free(spikes_host);

  return ok ? 0 : 1;
}
