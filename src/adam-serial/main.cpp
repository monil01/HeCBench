// Modified serial host driver: guarded CLI/allocations and optional evidence;
// original FP32 adam/reference arithmetic and 10000/200/100 contract retained.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <random>
#include "reference.h"
#include "state_io.h"
#include <errno.h>
#include <limits.h>

static int positive_int(const char *text) {
  if(!*text)return 0;
  for(const char *p=text;*p;++p)if(*p<'0'||*p>'9')return 0;
  errno=0;char *end;long value=strtol(text,&end,10);
  // The source int t<=time_step loop would overflow for INT_MAX.
  return errno||*end||value<1||value>=INT_MAX?0:(int)value;
}

template <typename T, typename G>
inline void adam (
        T* __restrict p,
        T* __restrict m,
        T* __restrict v,
  const G* __restrict g,
  const float b1,
  const float b2,
  const float eps,
  const float grad_scale,
  const float step_size,
  const int time_step,
  const size_t vector_size,
  adamMode_t mode,
  const float decay)
{
  for (size_t j = 0; j < vector_size; j++) {
    for (int t = 1; t <= time_step; t++) {
      T scaled_grad = g[j]/grad_scale;
      m[j] = b1*m[j] + (1.f-b1)*scaled_grad;
      v[j] = b2*v[j] + (1.f-b2)*scaled_grad*scaled_grad;
      float m_corrected = m[j] / (1.f-powf(b1, t));
      float v_corrected = v[j] / (1.f-powf(b2, t));
      float denom;
      if (mode == ADAM_MODE_0)
        denom = sqrtf(v_corrected + eps);
      else // Mode 1
        denom = sqrtf(v_corrected) + eps;
      float update = (m_corrected/denom) + (decay*p[j]);
      p[j] -= (step_size*update);
    }
  }
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    printf("Usage: %s <vector size> <number of time steps> <repeat>\n", argv[0]);
    return 1;
  }

  const int vector_size = positive_int(argv[1]);
  const int time_step = positive_int(argv[2]);
  const int repeat = positive_int(argv[3]);
  if(!vector_size||!time_step||!repeat)return 1;

  size_t size_bytes = vector_size * sizeof(float);

  float *m = (float*) malloc (size_bytes);
  float *v = (float*) malloc (size_bytes);
  float *g = (float*) malloc (size_bytes);
  float *p = (float*) malloc (size_bytes);
  float *r = (float*) malloc (size_bytes);
  if(!m||!v||!g||!p||!r) {
    fprintf(stderr,"Allocation failed\n");
    free(m);free(v);free(g);free(p);free(r);return 1;
  }

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dist(0, 1);
  for (int i = 0; i < vector_size; i++) {
    m[i] = dist(gen);
    v[i] = dist(gen);
    g[i] = dist(gen);
    r[i] = p[i] = dist(gen);
  }

  // Arbitrary constants
  const float step_size = 1e-3f;
  const float decay = 0.5f;
  const float beta1 = 0.9f;
  const float beta2 = 0.999f;
  const float eps = 1e-10f;
  const float grad_scale = 256.f;

  adamMode_t mode = ADAM_MODE_0;
  bool evidence_ok=adam_save(0,vector_size,time_step,repeat,m,v,g,p,r);

  {
    // Serial port: the -omp version keeps m,v device-only (map(to:...)) so the
    // host copy stays pristine for reference(). We snapshot and restore here.
    float *m_save = (float*) malloc (size_bytes);
    float *v_save = (float*) malloc (size_bytes);
    if(!m_save||!v_save) {
      fprintf(stderr,"Allocation failed\n");
      free(m_save);free(v_save);free(m);free(v);free(g);free(p);free(r);return 1;
    }
    memcpy(m_save, m, size_bytes);
    memcpy(v_save, v, size_bytes);

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      adam<float, float>(
        p, m, v, g,
        beta1, beta2,
        eps,
        grad_scale,
        step_size,
        time_step,
        vector_size,
        mode,
        decay);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time %f (ms)\n", time * 1e-6f / repeat);

    evidence_ok=adam_save(1,vector_size,time_step,repeat,m,v,g,p,r)&&evidence_ok;
    memcpy(m, m_save, size_bytes);
    memcpy(v, v_save, size_bytes);
    free(m_save);
    free(v_save);
  }

  // verify
  reference<float, float>(
    repeat,
    r, m, v, g,
    beta1, beta2,
    eps,
    grad_scale,
    step_size,
    time_step,
    vector_size,
    mode,
    decay);

  evidence_ok=adam_save(2,vector_size,time_step,repeat,m,v,g,p,r)&&evidence_ok;

  bool ok = true; 
  double cr = 0, cp = 0;
  for (int i = 0; i < vector_size; i++) {
    if (!isfinite(r[i]) || !isfinite(p[i]) || !isfinite(m[i]) || !isfinite(v[i]) ||
        !isfinite(g[i]) || fabsf(r[i] - p[i]) > 1e-3f) {
      ok = false;
      break;
    }
    cr += r[i]; cp += p[i];
  }

  printf("%s\n", ok ? "PASS" : "FAIL");
  printf("Checksum: %lf %lf\n", cr / vector_size, cp / vector_size);

  free(p);
  free(m);
  free(v);
  free(g);
  free(r);
  return ok&&evidence_ok?0:1;
}
