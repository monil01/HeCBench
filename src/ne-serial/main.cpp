#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };

static float3 make_float3(float x, float y, float z) { float3 v = {x, y, z}; return v; }
static float4 make_float4(float x, float y, float z, float w) { float4 v = {x, y, z, w}; return v; }
static float3 sub3(float3 a, float3 b) { return make_float3(a.x - b.x, a.y - b.y, a.z - b.z); }
static float3 mul3(float3 a, float b) { return make_float3(a.x * b, a.y * b, a.z * b); }
static float dot3(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static float3 cross3(float3 a, float3 b)
{
  return make_float3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static float3 normalize3(float3 v)
{
  float d = dot3(v, v);
  if (d == 0.0f) return make_float3(0.0f, 0.0f, 0.0f);
  return mul3(v, 1.0f / std::sqrt(d));
}

static float4 normalEstimate(const float3 *points, int idx, int width, int height)
{
  float3 query_pt = points[idx];
  if (std::isnan(query_pt.z)) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  int xIdx = idx % width;
  int yIdx = idx / width;
  bool west_valid = (xIdx > 1) && !std::isnan(points[idx - 1].z) &&
                    std::fabs(points[idx - 1].z - query_pt.z) < 200.0f;
  bool east_valid = (xIdx < width - 1) && !std::isnan(points[idx + 1].z) &&
                    std::fabs(points[idx + 1].z - query_pt.z) < 200.0f;
  bool north_valid = (yIdx > 1) && !std::isnan(points[idx - width].z) &&
                     std::fabs(points[idx - width].z - query_pt.z) < 200.0f;
  bool south_valid = (yIdx < height - 1) && !std::isnan(points[idx + width].z) &&
                     std::fabs(points[idx + width].z - query_pt.z) < 200.0f;
  float3 horiz, vert;
  if (west_valid && east_valid) horiz = sub3(points[idx + 1], points[idx - 1]);
  if (west_valid && !east_valid) horiz = sub3(points[idx], points[idx - 1]);
  if (!west_valid && east_valid) horiz = sub3(points[idx + 1], points[idx]);
  if (!west_valid && !east_valid) return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  if (south_valid && north_valid) vert = sub3(points[idx - width], points[idx + width]);
  if (south_valid && !north_valid) vert = sub3(points[idx], points[idx + width]);
  if (!south_valid && north_valid) vert = sub3(points[idx - width], points[idx]);
  if (!south_valid && !north_valid) return make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  float3 normal = cross3(horiz, vert);
  float curvature = std::fabs(horiz.z) > 0.04f || std::fabs(vert.z) > 0.04f ||
                    !west_valid || !east_valid || !north_valid || !south_valid;
  float3 mc = normalize3(normal);
  if (dot3(query_pt, mc) > 0.0f) mc = mul3(mc, -1.0f);
  return make_float4(mc.x, mc.y, mc.z, curvature);
}

static void ne_serial(const float3 *points, float4 *normal_points, int width, int height)
{
  int numPts = width * height;
  for (int idx = 0; idx < numPts; idx++) normal_points[idx] = normalEstimate(points, idx, width, height);
}

int main(int argc, char **argv)
{
  if (argc != 4) {
    std::printf("Usage: %s <width> <height> <repeat>\n", argv[0]);
    return 1;
  }
  int width = std::atoi(argv[1]);
  int height = std::atoi(argv[2]);
  int repeat = std::atoi(argv[3]);
  if (width <= 1 || height <= 1 || repeat <= 0) return 1;
  int numPts = width * height;
  float3 *points = (float3 *)std::malloc((size_t)numPts * sizeof(float3));
  float4 *normal_points = (float4 *)std::malloc((size_t)numPts * sizeof(float4));
  float4 *ref = (float4 *)std::malloc((size_t)numPts * sizeof(float4));
  if (!points || !normal_points || !ref) return 1;
  std::srand(123);
  for (int i = 0; i < numPts; i++) {
    points[i].x = (float)(std::rand() % width);
    points[i].y = (float)(std::rand() % height);
    points[i].z = (float)(std::rand() % 256);
  }
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) ne_serial(points, normal_points, width, height);
  auto end = std::chrono::steady_clock::now();
  long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n", ns * 1e-9f / repeat);
  ne_serial(points, ref, width, height);
  float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
  bool ok = true;
  for (int i = 0; i < numPts; i++) {
    sx += normal_points[i].x; sy += normal_points[i].y; sz += normal_points[i].z; sw += normal_points[i].w;
    if (std::fabs(normal_points[i].x - ref[i].x) > 1e-6f ||
        std::fabs(normal_points[i].y - ref[i].y) > 1e-6f ||
        std::fabs(normal_points[i].z - ref[i].z) > 1e-6f ||
        std::fabs(normal_points[i].w - ref[i].w) > 1e-6f) ok = false;
  }
  std::printf("Checksum: x=%f y=%f z=%f w=%f\n", sx, sy, sz, sw);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  std::free(points); std::free(normal_points); std::free(ref);
  return ok ? 0 : 1;
}
