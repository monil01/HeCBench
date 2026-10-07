#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define F(x) (1.0f + ((x) - 1.0f) / 4.0f)

const int DIM = 30;
const float START_RANGE_MIN = -5.12f;
const float START_RANGE_MAX = 5.12f;
const float OMEGA = 0.5f;
const float c1 = 1.5f;
const float c2 = 1.5f;
const float phi = 3.1415f;

static float getRandom(float low, float high) {
  return low + float(((high - low) + 1.0f) * rand() /
                     ((float)RAND_MAX + 1.0f));
}

static float getRandomClamped(int seed) {
  srand(seed);
  return (float)rand() / (float)RAND_MAX;
}

static float fitness_function(const float x[]) {
  float res = 0.0f;
  const float y1 = F(x[0]);
  const float yn = F(x[DIM - 1]);

  res += powf(sinf(phi * y1), 2.0f) + powf(yn - 1.0f, 2.0f);

  for (int i = 0; i < DIM - 1; i++) {
    const float y = F(x[i]);
    const float yp = F(x[i + 1]);
    res += powf(y - 1.0f, 2.0f) *
           (1.0f + 10.0f * powf(sinf(phi * yp), 2.0f));
  }

  return res;
}

static void pso(int p,
                int r,
                float* positions,
                float* velocities,
                float* pBests,
                float* gBest) {
  float tempParticle1[DIM];
  float tempParticle2[DIM];

  for (int iter = 0; iter < r; iter++) {
    const float rp = getRandomClamped(iter);
    const float rg = getRandomClamped(r - iter);

    for (int i = 0; i < p * DIM; i++) {
      velocities[i] = OMEGA * velocities[i] +
                      c1 * rp * (pBests[i] - positions[i]) +
                      c2 * rg * (gBest[i % DIM] - positions[i]);
      positions[i] += velocities[i];
    }

    for (int i = 0; i < p * DIM; i += DIM) {
      for (int j = 0; j < DIM; j++) {
        tempParticle1[j] = positions[i + j];
        tempParticle2[j] = pBests[i + j];
      }

      if (fitness_function(tempParticle1) < fitness_function(tempParticle2)) {
        for (int j = 0; j < DIM; j++) {
          pBests[i + j] = tempParticle1[j];
        }

        if (fitness_function(tempParticle1) < 130.0f) {
          for (int j = 0; j < DIM; j++) {
            gBest[j] += tempParticle1[j];
          }
        }
      }
    }
  }
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage: %s <number of particles> <repeat>\n", argv[0]);
    return 1;
  }

  const int p = atoi(argv[1]);
  const int r = atoi(argv[2]);

  printf("Number of particles is %d\n", p);
  printf("Number of dimensions is %d\n", DIM);

  const size_t size = (size_t)p * (size_t)DIM;
  const size_t size_byte = sizeof(float) * size;

  float* positions = (float*)malloc(size_byte);
  float* velocities = (float*)malloc(size_byte);
  float* pBests = (float*)malloc(size_byte);
  float* positions_ref = (float*)malloc(size_byte);
  float* velocities_ref = (float*)malloc(size_byte);
  float* pBests_ref = (float*)malloc(size_byte);
  float* gBest = (float*)malloc(sizeof(float) * DIM);
  float* gBest_ref = (float*)malloc(sizeof(float) * DIM);

  if (!positions || !velocities || !pBests || !positions_ref ||
      !velocities_ref || !pBests_ref || !gBest || !gBest_ref) {
    printf("Allocation failed\n");
    free(positions);
    free(velocities);
    free(pBests);
    free(positions_ref);
    free(velocities_ref);
    free(pBests_ref);
    free(gBest);
    free(gBest_ref);
    return 1;
  }

  srand(123);
  for (size_t i = 0; i < size; i++) {
    positions[i] = getRandom(START_RANGE_MIN, START_RANGE_MAX);
    positions_ref[i] = positions[i];
    pBests[i] = positions[i];
    pBests_ref[i] = positions[i];
    velocities[i] = 0.0f;
    velocities_ref[i] = 0.0f;
  }

  for (int i = 0; i < DIM; i++) {
    gBest[i] = pBests[i];
    gBest_ref[i] = pBests_ref[i];
  }

  printf("\nExecute PSO serial reference\n");
  const auto start = std::chrono::steady_clock::now();
  pso(p, r, positions, velocities, pBests, gBest);
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  printf("Average kernel execution time %f (us)\n", time * 1e-3f / r);
  printf("Result=%f\n", fitness_function(gBest));

  pso(p, r, positions_ref, velocities_ref, pBests_ref, gBest_ref);

  bool ok = true;
  for (size_t i = 0; i < size; i++) {
    if (fabsf(pBests_ref[i] - pBests[i]) > 1e-3f) {
      printf("@%zu %f %f\n", i, pBests_ref[i], pBests[i]);
      ok = false;
      break;
    }
  }

  printf("%s\n", ok ? "PASS" : "FAIL");

  free(positions);
  free(velocities);
  free(pBests);
  free(positions_ref);
  free(velocities_ref);
  free(pBests_ref);
  free(gBest);
  free(gBest_ref);
  return 0;
}
