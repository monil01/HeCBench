// Serial translation of marchingCubes-cuda/main.cu. See LICENSE.
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>
#include "tables.h"
#include "count_reference.h"

constexpr unsigned N = 1024, Nd2 = N / 2;
constexpr unsigned gridXLv1 = (N - 1) / 15;
constexpr unsigned gridYLv1 = (N - 1) / 15;
constexpr unsigned gridZLv1 = (N - 1) / 63;
constexpr unsigned blockNum = gridXLv1 * gridYLv1 * gridZLv1;
constexpr unsigned voxelNumLv2 = 5 * 5 * 9;
constexpr unsigned gridXLv2 = gridXLv1 * 5, gridYLv2 = gridYLv1 * 5;
constexpr float isoValue = -0.9f;

static float f(unsigned x, unsigned /*y*/, unsigned z) {
  constexpr float d = 2.0f / N;
  // CUDA uses unsigned subtraction then int conversion, and z twice.
  // Signed subtraction below is equivalent over this bounded grid.
  float xf = (int(x) - int(Nd2)) * d;
  float yf = (int(z) - int(Nd2)) * d;
  float zf = (int(z) - int(Nd2)) * d;
  return 1.f - 16.f * xf * yf * zf - 4.f * (xf * xf + yf * yf + zf * zf);
}

static float zeroPoint(unsigned x, float v0, float v1) {
  return ((x * (v1 - isoValue) + (x + 1) * (isoValue - v0)) /
          (v1 - v0) - Nd2) * (2.0f / N);
}
static float transformToCoord(unsigned x) {
  return (int(x) - int(Nd2)) * (2.0f / N);
}
static unsigned popcount(unsigned x) {
  unsigned n = 0;
  while (x) { n += x & 1; x >>= 1; }
  return n;
}
struct Range { float lo, hi; };
struct Origin { unsigned x, y, z; };
static Origin origin1(unsigned id) {
  return {id % gridXLv1 * 15, id / gridXLv1 % gridYLv1 * 15,
          id / (gridXLv1 * gridYLv1) * 63};
}
static Origin origin2(unsigned id) {
  return {id % gridXLv2 * 3, id / gridXLv2 % gridYLv2 * 3,
          id / (gridXLv2 * gridYLv2) * 7};
}
static Range range(Origin o, unsigned nx, unsigned ny, unsigned nz) {
  Range r{f(o.x, o.y, o.z), f(o.x, o.y, o.z)};
  for (unsigned y = 0; y < ny; ++y)
    for (unsigned x = 0; x < nx; ++x)
      for (unsigned z = 0; z < nz; ++z) {
        float v = f(o.x + x, o.y + y, o.z + z);
        r.lo = std::min(r.lo, v); r.hi = std::max(r.hi, v);
      }
  return r;
}
static bool active(Range r) { return r.lo <= isoValue && r.hi >= isoValue; }
static void computeMinMaxLv1(std::vector<Range>& mm) {
  for (unsigned id = 0; id < blockNum; ++id)
    mm[id] = range(origin1(id), 16, 16, 64);
}
static void compactLv1(const std::vector<Range>& mm, std::vector<unsigned>& ids) {
  ids.clear();
  // Preserve the CUDA floor division in its launch extent.
  for (unsigned id = 0; id < blockNum / 128 * 128; ++id)
    if (active(mm[id])) ids.push_back(id);
}
static void computeMinMaxLv2(const std::vector<unsigned>& ids,
                             std::vector<Range>& mm) {
  mm.resize(ids.size() * voxelNumLv2);
  for (unsigned b = 0; b < ids.size(); ++b) {
    Origin o = origin1(ids[b]);
    for (unsigned z = 0; z < 9; ++z)
      for (unsigned y = 0; y < 5; ++y)
        for (unsigned x = 0; x < 5; ++x)
          mm[b * voxelNumLv2 + x + 5 * (y + 5 * z)] =
            range({o.x + 3 * x, o.y + 3 * y, o.z + 7 * z}, 4, 4, 8);
  }
}
static void compactLv2(const std::vector<unsigned>& ids1,
                       const std::vector<Range>& mm, std::vector<unsigned>& ids2) {
  ids2.clear();
  for (unsigned id = 0; id < mm.size(); ++id) if (active(mm[id])) {
    unsigned b1 = ids1[id / voxelNumLv2], b2 = id % voxelNumLv2;
    unsigned x1 = b1 % gridXLv1, x2 = b2 % 5;
    unsigned y1 = b1 / gridXLv1 % gridYLv1, y2 = b2 / 5 % 5;
    unsigned z1 = b1 / (gridXLv1 * gridYLv1), z2 = b2 / 25;
    ids2.push_back(x2 + 5 * (x1 + gridXLv1 *
                        (y2 + 5 * (y1 + gridYLv1 * (z1 * 9 + z2)))));
  }
}
struct Result {
  unsigned vertices = 0, triangles = 0;
  unsigned long long indices = 0;
  float cx = 0, cy = 0, cz = 0, zp = 0;
};
static unsigned cubeCase(const float v[9][5][5], unsigned x, unsigned y, unsigned z) {
  unsigned c = 0;
  if (v[z][y][x] < isoValue) c |= 1;
  if (v[z][y][x+1] < isoValue) c |= 2;
  if (v[z][y+1][x+1] < isoValue) c |= 4;
  if (v[z][y+1][x] < isoValue) c |= 8;
  if (v[z+1][y][x] < isoValue) c |= 16;
  if (v[z+1][y][x+1] < isoValue) c |= 32;
  if (v[z+1][y+1][x+1] < isoValue) c |= 64;
  if (v[z+1][y+1][x] < isoValue) c |= 128;
  return c;
}
static void generatingBlock(Origin o, Result& r) {
  float value[9][5][5];
  unsigned short vertexIndices[8][4][4];
  unsigned cases[8][4][4], triangleCounts[8][4][4];
  // Initialize the unused far corner too; CUDA leaves it undefined, but
  // its eds=0 thread never contributes vertices or triangles.
  for (unsigned z = 0; z < 9; ++z)
    for (unsigned y = 0; y < 5; ++y)
      for (unsigned x = 0; x < 5; ++x)
        value[z][y][x] = f(o.x+x, o.y+y, o.z+z);
  unsigned nv = 0, nt = 0;
  for (unsigned z = 0; z < 8; ++z)
    for (unsigned y = 0; y < 4; ++y)
      for (unsigned x = 0; x < 4; ++x) {
        unsigned eds = 7;
        if (x == 3) eds &= 6;
        if (y == 3) eds &= 5;
        if (z == 7) eds &= 3;
        eds <<= 13;
        unsigned c = cases[z][y][x] = cubeCase(value, x, y, z);
        unsigned de = eds ? distinctEdgesTable[c] : 0;
        unsigned ntri = triangleCounts[z][y][x] = eds == 0xe000 ? de & 7 : 0;
        de &= eds;
        vertexIndices[z][y][x] = static_cast<unsigned short>(nv | de);
        nv += popcount(de); nt += ntri;
      }
  unsigned base = r.vertices;
  r.vertices += nv; r.triangles += nt;
  for (unsigned z = 0; z < 8; ++z)
    for (unsigned y = 0; y < 4; ++y)
      for (unsigned x = 0; x < 4; ++x) {
        unsigned c = cases[z][y][x];
        for (unsigned t = 0; t < triangleCounts[z][y][x]; ++t)
          for (unsigned k = 0; k < 3; ++k) {
            uchar4 e = edgeIDTable[triTable[16*c+3*t+k]];
            unsigned vi = vertexIndices[z+e.z][y+e.y][x+e.x];
            unsigned local = popcount(vi >> (16-e.w)) + (vi & 0x1fff);
            r.indices += static_cast<unsigned long long>(base + local);
          }
        unsigned de = vertexIndices[z][y][x] & 0xe000;
        float zp = 0, cx = 0, cy = 0, cz = 0;
        float v = value[z][y][x];
        if (de & (1<<15)) {
          zp = zeroPoint(o.x+x, v, value[z][y][x+1]);
          cy = transformToCoord(o.y+y); cz = transformToCoord(o.z+z);
        }
        if (de & (1<<14)) {
          cx = transformToCoord(o.x+x);
          zp += zeroPoint(o.y+y, v, value[z][y+1][x]);
          cz += transformToCoord(o.z+z);
        }
        if (de & (1<<13)) {
          cx += transformToCoord(o.x+x); cy += transformToCoord(o.y+y);
          zp += zeroPoint(o.z+z, v, value[z+1][y][x]);
        }
        r.cx += cx; r.cy += cy; r.cz += cz; r.zp += zp;
      }
}
static void generatingTriangles(const std::vector<unsigned>& ids, Result& r) {
  for (unsigned id : ids) generatingBlock(origin2(id), r);
}
// Keep the rendering simulation observable without extending standard stdout.
static volatile unsigned long long indexSink;
static volatile float coordSink[4];

#ifndef MARCHINGCUBES_ORACLE
int main(int argc, char** argv) {
  if (argc != 2) { std::printf("Usage: %s <repeat>\n", argv[0]); return 1; }
  char* end = nullptr;
  unsigned long repeat = std::strtoul(argv[1], &end, 10);
  if (!*argv[1] || *end || argv[1][0] == '-' || !repeat || repeat > UINT_MAX) {
    std::fprintf(stderr, "repeat must be a positive unsigned integer\n"); return 1;
  }
  std::vector<Range> mm1(blockNum), mm2;
  std::vector<unsigned> ids1, ids2;
  Result r;
  unsigned countedBlockNumLv2 = 0;
  float time = 0;
  // Generalize the source's explicitly problem-size-specific count gold.
  // This independent oracle runs once, outside the timed rendering stages.
  const count_reference::Counts expected = count_reference::counts(N);
  bool ok = N != 1024 || (expected.blocks1 == 8296 && expected.blocks2 == 240380 &&
                          expected.vertices == 4856560 && expected.triangles == 6101640);
  for (unsigned long iteration = 0; iteration < repeat; ++iteration) {
    r = Result{};
    computeMinMaxLv1(mm1); compactLv1(mm1, ids1);
    computeMinMaxLv2(ids1, mm2); compactLv2(ids1, mm2, ids2);
    countedBlockNumLv2 = unsigned(ids2.size());
    auto start = std::chrono::steady_clock::now();
    generatingTriangles(ids2, r);
    auto endTime = std::chrono::steady_clock::now();
    time += std::chrono::duration_cast<std::chrono::nanoseconds>(endTime-start).count();
    indexSink = r.indices;
    coordSink[0] = r.cx; coordSink[1] = r.cy; coordSink[2] = r.cz; coordSink[3] = r.zp;
    ok = ok && ids1.size() == expected.blocks1 && ids2.size() == expected.blocks2 &&
         r.vertices == expected.vertices && r.triangles == expected.triangles &&
         std::isfinite(r.cx) && std::isfinite(r.cy) &&
         std::isfinite(r.cz) && std::isfinite(r.zp);
    // Match the source's per-iteration level-two allocation lifetime.
    std::vector<Range>().swap(mm2);
    std::vector<unsigned>().swap(ids2);
  }
  std::printf("Block Lv1: %u\nBlock Lv2: %u\n", unsigned(ids1.size()), countedBlockNumLv2);
  std::printf("Vertices Size: %u\nTriangles Size: %u\n", countedBlockNumLv2*304, countedBlockNumLv2*315*3);
  std::printf("Vertices: %u\nTriangles: %u\n", r.vertices, r.triangles);
  std::printf("Average kernel execution time (generatingTriangles): %f (s)\n",
              (time*1e-9f)/repeat);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
#endif
