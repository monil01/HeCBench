#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

struct float2 {
  float x;
  float y;
};

static inline float hd(const float2 ap, const float2 bp) {
  return (ap.x - bp.x) * (ap.x - bp.x) +
         (ap.y - bp.y) * (ap.y - bp.y);
}

static float computeDistance(const float2* Apoints,
                             const float2* Bpoints,
                             const int numA,
                             const int numB) {
  float distance = -1.0f;

  for (int i = 0; i < numA; i++) {
    float d = FLT_MAX;
    const float2 p = Apoints[i];
    for (int j = 0; j < numB; j++) {
      const float t = hd(p, Bpoints[j]);
      d = std::min(t, d);
    }
    distance = std::max(distance, d);
  }

  return distance;
}

static float hausdorff_distance(const float2 Apoints[],
                                const float2 Bpoints[],
                                int numA,
                                int numB) {
  const float hAB = computeDistance(Apoints, Bpoints, numA, numB);
  const float hBA = computeDistance(Bpoints, Apoints, numB, numA);
  return std::max(hAB, hBA);
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: %s <number of points in space A>", argv[0]);
    printf(" <number of points in space B> <repeat>\n");
    return 1;
  }

  const int num_Apoints = atoi(argv[1]);
  const int num_Bpoints = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  float2* h_Apoints =
      (float2*)malloc(sizeof(float2) * (size_t)num_Apoints);
  float2* h_Bpoints =
      (float2*)malloc(sizeof(float2) * (size_t)num_Bpoints);

  if (!h_Apoints || !h_Bpoints) {
    printf("Allocation failed\n");
    free(h_Apoints);
    free(h_Bpoints);
    return 1;
  }

  srand(123);
  for (int i = 0; i < num_Apoints; i++) {
    h_Apoints[i].x = (float)rand() / (float)RAND_MAX;
    h_Apoints[i].y = (float)rand() / (float)RAND_MAX;
  }

  for (int i = 0; i < num_Bpoints; i++) {
    h_Bpoints[i].x = (float)rand() / (float)RAND_MAX;
    h_Bpoints[i].y = (float)rand() / (float)RAND_MAX;
  }

  float h_distance[2] = {-1.0f, -1.0f};
  double time = 0.0;

  for (int i = 0; i < repeat; i++) {
    h_distance[0] = -1.0f;
    h_distance[1] = -1.0f;

    const auto start = std::chrono::steady_clock::now();

    h_distance[0] = computeDistance(h_Apoints, h_Bpoints,
                                    num_Apoints, num_Bpoints);
    h_distance[1] = computeDistance(h_Bpoints, h_Apoints,
                                    num_Bpoints, num_Apoints);

    const auto end = std::chrono::steady_clock::now();
    time +=
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
            .count();
  }

  printf("Average execution time of kernels: %f (ms)\n",
         (time * 1e-6f) / repeat);

  printf("Verifying the result may take a while..\n");
  const float r_distance = hausdorff_distance(h_Apoints, h_Bpoints,
                                             num_Apoints, num_Bpoints);
  const float t_distance = std::max(h_distance[0], h_distance[1]);

  const bool error = (fabsf(t_distance - r_distance)) > 1e-3f;
  printf("%s\n", error ? "FAIL" : "PASS");

  free(h_Apoints);
  free(h_Bpoints);
  return 0;
}
