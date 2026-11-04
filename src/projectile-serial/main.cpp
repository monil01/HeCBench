#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

static const float kPIValue = 3.1415f;
static const float kGValue = 9.81f;
static const int num_elements = 10000000;

struct Projectile {
  float angle;
  float velocity;
  float range;
  float total_time;
  float max_height;
};

static void compute(const Projectile *input, Projectile *output, int n) {
  for (int i = 0; i < n; i++) {
    float proj_angle = input[i].angle;
    float proj_vel = input[i].velocity;
    float sin_value = sinf(proj_angle * kPIValue / 180.0f);
    float cos_value = cosf(proj_angle * kPIValue / 180.0f);
    float total_time = fabsf((2.0f * proj_vel * sin_value)) / kGValue;
    float max_range = fabsf(proj_vel * total_time * cos_value);
    float max_height = (proj_vel * proj_vel * sin_value * sin_value) / (2.0f * kGValue);
    output[i] = {proj_angle, proj_vel, max_range, total_time, max_height};
  }
}

static bool different(const Projectile &a, const Projectile &b) {
  float err = 1.0f;
  return fabsf(a.angle - b.angle) > err || fabsf(a.velocity - b.velocity) > err ||
         fabsf(a.range - b.range) > err || fabsf(a.total_time - b.total_time) > err ||
         fabsf(a.max_height - b.max_height) > err;
}

int main(int argc, char *argv[]) {
  if (argc != 2 && argc != 3) {
    std::printf("Usage: %s <repeat> [num_elements]\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);
  const int n = argc == 3 ? std::atoi(argv[2]) : num_elements;
  Projectile *input = (Projectile *)std::malloc((size_t)n * sizeof(Projectile));
  Projectile *out = (Projectile *)std::malloc((size_t)n * sizeof(Projectile));
  Projectile *ref = (Projectile *)std::malloc((size_t)n * sizeof(Projectile));
  if (!input || !out || !ref) return 2;

  std::srand(2);
  for (int i = 0; i < n; i++) {
    input[i] = {(float)(std::rand() % 90 + 10), (float)(std::rand() % 400 + 10), 1.0f, 1.0f, 1.0f};
    out[i] = {0, 0, 0, 0, 0};
    ref[i] = {0, 0, 0, 0, 0};
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) compute(input, out, n);
  auto end = std::chrono::steady_clock::now();
  long time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  compute(input, ref, n);
  bool ok = true;
  for (int i = 0; i < n; i++) {
    if (different(out[i], ref[i])) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(input);
  std::free(out);
  std::free(ref);
  return ok ? 0 : 1;
}
