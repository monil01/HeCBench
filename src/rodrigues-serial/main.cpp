#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

struct __attribute__((__aligned__(16))) float3 {
  float x, y, z;
};

struct __attribute__((__aligned__(16))) float4 {
  float x, y, z, w;
};

static void sincos_serial(float angle, float* s, float* c) {
  *s = std::sin(angle);
  *c = std::cos(angle);
}

static void rotate(int n, float angle, float3 w, float3* d) {
  for (int i = 0; i < n; i++) {
    float s, c;
    sincos_serial(angle, &s, &c);
    const float3 p = d[i];
    const float mc = 1.0f - c;

    const float m1 = c + w.x * w.x * mc;
    const float m2 = w.z * s + w.x * w.y * mc;
    const float m3 = -w.y * s + w.x * w.z * mc;
    const float m4 = -w.z * s + w.x * w.y * mc;
    const float m5 = c + w.y * w.y * mc;
    const float m6 = w.x * s + w.y * w.z * mc;
    const float m7 = w.y * s + w.x * w.z * mc;
    const float m8 = -w.x * s + w.y * w.z * mc;
    const float m9 = c + w.z * w.z * mc;

    d[i] = {p.x * m1 + p.y * m2 + p.z * m3,
            p.x * m4 + p.y * m5 + p.z * m6,
            p.x * m7 + p.y * m8 + p.z * m9};
  }
}

static void rotate2(int n, float angle, float3 w, float4* d) {
  for (int i = 0; i < n; i++) {
    float s, c;
    sincos_serial(angle, &s, &c);
    const float4 p = d[i];
    const float mc = 1.0f - c;

    const float m1 = c + w.x * w.x * mc;
    const float m2 = w.z * s + w.x * w.y * mc;
    const float m3 = -w.y * s + w.x * w.z * mc;
    const float m4 = -w.z * s + w.x * w.y * mc;
    const float m5 = c + w.y * w.y * mc;
    const float m6 = w.x * s + w.y * w.z * mc;
    const float m7 = w.y * s + w.x * w.z * mc;
    const float m8 = -w.x * s + w.y * w.z * mc;
    const float m9 = c + w.z * w.z * mc;

    d[i] = {p.x * m1 + p.y * m2 + p.z * m3,
            p.x * m4 + p.y * m5 + p.z * m6,
            p.x * m7 + p.y * m8 + p.z * m9,
            0.0f};
  }
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of points> <repeat>\n", argv[0]);
    return 1;
  }

  const int n = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  const float wx = -0.3f, wy = -0.6f, wz = 0.15f;
  const float norm = 1.0f / std::sqrt(wx * wx + wy * wy + wz * wz);
  const float3 w = {wx * norm, wy * norm, wz * norm};
  const float angle = 0.5f;

  float3* h = static_cast<float3*>(std::malloc(sizeof(float3) * n));
  float4* h2 = static_cast<float4*>(std::malloc(sizeof(float4) * n));
  if (!h || !h2) {
    std::fprintf(stderr, "Allocation failed\n");
    return 1;
  }

  std::srand(123);
  for (int i = 0; i < n; i++) {
    const float a = static_cast<float>(std::rand());
    const float b = static_cast<float>(std::rand());
    const float c = static_cast<float>(std::rand());
    const float d = std::sqrt(a * a + b * b + c * c);
    h[i] = {a / d, b / d, c / d};
    h2[i] = {a / d, b / d, c / d, 0.0f};
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    rotate(n, angle, w, h);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time (float3): %f (us)\n",
              (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    rotate2(n, angle, w, h2);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time (float4): %f (us)\n",
              (time * 1e-3f) / repeat);

  float max_diff = 0.0f;
  for (int i = 0; i < n; i++) {
    max_diff = std::fmax(max_diff, std::fabs(h[i].x - h2[i].x));
    max_diff = std::fmax(max_diff, std::fabs(h[i].y - h2[i].y));
    max_diff = std::fmax(max_diff, std::fabs(h[i].z - h2[i].z));
  }
  std::printf("%s\n", max_diff <= 1e-6f ? "PASS" : "FAIL");

  std::free(h);
  std::free(h2);
  return max_diff <= 1e-6f ? 0 : 2;
}
