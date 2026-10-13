// Independent geometric oracle: no packed distinct-edge data, prefix counts,
// or edgeIDTable are used to construct expected vertices and triangle IDs.
#define MARCHINGCUBES_ORACLE
#include "main.cpp"

static void require(bool ok, const char* message) {
  if (!ok) { std::fprintf(stderr, "FAIL oracle: %s\n", message); std::exit(1); }
}
static double field(unsigned x, unsigned z) {
  double a = (double(x)-512)/512, b = (double(z)-512)/512;
  return 1 - 16*a*b*b - 4*(a*a+2*b*b);
}
static bool near(double a, double b, double tolerance) {
  return std::isfinite(a) && std::isfinite(b) &&
         std::abs(a-b) <= tolerance*std::max(1.0, std::abs(b));
}
static Range independentRange(unsigned x, unsigned z, unsigned nx, unsigned nz) {
  double low = std::numeric_limits<double>::infinity(), high = -low;
  for (unsigned k = z; k < z+nz; ++k)
    for (unsigned i = x; i < x+nx; ++i) {
      double v = field(i,k); low = std::min(low,v); high = std::max(high,v);
    }
  return {float(low),float(high)};
}
// Conventional cube corners and edge endpoint pairs, independent of CUDA's
// compact owner encoding.
static constexpr unsigned corner[8][3] = {
  {0,0,0},{1,0,0},{1,1,0},{0,1,0},
  {0,0,1},{1,0,1},{1,1,1},{0,1,1}
};
static constexpr unsigned ends[12][2] = {
  {0,1},{1,2},{2,3},{3,0},{4,5},{5,6},
  {6,7},{7,4},{0,4},{1,5},{2,6},{3,7}
};
static unsigned independentCase(Origin o, unsigned x, unsigned z) {
  unsigned c = 0;
  for (unsigned k = 0; k < 8; ++k)
    if (field(o.x+x+corner[k][0],o.z+z+corner[k][2]) < double(isoValue)) c |= 1u<<k;
  return c;
}
static Result oracleBlock(Origin o) {
  int edgeIndex[8][4][4][3];
  Result r;
  for (unsigned z = 0; z < 8; ++z)
    for (unsigned y = 0; y < 4; ++y)
      for (unsigned x = 0; x < 4; ++x) {
        double sums[4] = {};
        unsigned p[3] = {o.x+x,o.y+y,o.z+z};
        for (unsigned axis = 0; axis < 3; ++axis) {
          // Preserve the source's reversed x/z boundary mask. Even a
          // suppressed edge is addressed as its insertion rank by CUDA.
          edgeIndex[z][y][x][axis] = int(r.vertices);
          if ((axis == 0 && z == 7) || (axis == 1 && y == 3) ||
              (axis == 2 && x == 3)) continue;
          unsigned q[3] = {p[0],p[1],p[2]}; ++q[axis];
          double v0 = field(p[0],p[2]), v1 = field(q[0],q[2]);
          if ((v0 < isoValue) == (v1 < isoValue)) continue;
          ++r.vertices;
          double fraction = (double(isoValue)-v0)/(v1-v0);
          require(fraction >= 0 && fraction <= 1, "intersection inside edge");
          double interpolated = v0 + fraction*(v1-v0);
          require(near(interpolated,isoValue,1e-12), "linear interpolation residual");
          sums[3] += (double(p[axis])+fraction-512)/512;
          for (unsigned a = 0; a < 3; ++a)
            if (a != axis) sums[a] += (double(p[a])-512)/512;
        }
        r.cx += float(sums[0]); r.cy += float(sums[1]);
        r.cz += float(sums[2]); r.zp += float(sums[3]);
      }
  for (unsigned z = 0; z < 7; ++z)
    for (unsigned y = 0; y < 3; ++y)
      for (unsigned x = 0; x < 3; ++x) {
        unsigned c = independentCase(o,x,z), entries = 0;
        while (entries < 16 && triTable[c*16+entries] >= 0) {
          unsigned e = unsigned(triTable[c*16+entries]);
          unsigned a = ends[e][0], b = ends[e][1];
          unsigned axis = 0;
          while (corner[a][axis] == corner[b][axis]) ++axis;
          unsigned px = x+std::min(corner[a][0],corner[b][0]);
          unsigned py = y+std::min(corner[a][1],corner[b][1]);
          unsigned pz = z+std::min(corner[a][2],corner[b][2]);
          int id = edgeIndex[pz][py][px][axis];
          require(id >= 0 && unsigned(id) <= r.vertices, "triangle insertion rank bounds");
          r.indices += unsigned(id); ++entries;
        }
        require(entries % 3 == 0, "complete triangles");
        r.triangles += entries/3;
      }
  return r;
}

int main() {
  for (unsigned c = 0; c < 256; ++c) {
    unsigned edgeMask = 0, count = 0;
    for (unsigned e = 0; e < 12; ++e)
      if (((c>>ends[e][0])&1) != ((c>>ends[e][1])&1)) edgeMask |= 1u<<e;
    require(edgeMask == edgeTable[c], "256-case edge table sign test");
    while (count < 16 && triTable[c*16+count] != -1) {
      int e = triTable[c*16+count];
      require(e >= 0 && e < 12 && (edgeMask & (1u<<e)), "table edge crosses sign boundary");
      ++count;
    }
    require(count <= 15 && count % 3 == 0, "table triangle count");
    unsigned packed = ((edgeMask&1) ? 0x8000 : 0) |
                      ((edgeMask&8) ? 0x4000 : 0) |
                      ((edgeMask&256) ? 0x2000 : 0) | count/3;
    require(packed == distinctEdgesTable[c], "independent packed-table reconstruction");
  }
  require(f(512,0,512) == 1 && f(0,999,512) == -3 && f(512,0,0) == -7,
          "analytical field values and unused y");
  require(near(zeroPoint(512,-1,1),(512.05-512)/512,1e-6), "analytical zero point");

  std::vector<Range> mm1(blockNum), mm2;
  std::vector<unsigned> ids1, ids2, expected1, expected2;
  computeMinMaxLv1(mm1); compactLv1(mm1,ids1);
  for (unsigned id = 0; id < blockNum; ++id) {
    unsigned x = id%68*15, z = id/(68*68)*63;
    Range expected = independentRange(x,z,16,64);
    require(near(mm1[id].lo,expected.lo,2e-6) && near(mm1[id].hi,expected.hi,2e-6),
            "every level-one range vs double field enumeration");
    if (id < blockNum/128*128 && expected.lo <= isoValue && expected.hi >= isoValue)
      expected1.push_back(id);
  }
  require(ids1 == expected1, "complete level-one compaction list");
  computeMinMaxLv2(ids1,mm2); compactLv2(ids1,mm2,ids2);
  unsigned entry = 0;
  for (unsigned id : expected1) {
    unsigned x1 = id%68, y1 = id/68%68, z1 = id/(68*68);
    for (unsigned z = 0; z < 9; ++z)
      for (unsigned y = 0; y < 5; ++y)
        for (unsigned x = 0; x < 5; ++x) {
          Range expected = independentRange(x1*15+x*3,z1*63+z*7,4,8);
          require(near(mm2[entry].lo,expected.lo,2e-6) && near(mm2[entry].hi,expected.hi,2e-6),
                  "every level-two range vs double field enumeration");
          ++entry;
          if (expected.lo <= isoValue && expected.hi >= isoValue)
            expected2.push_back(x1*5+x + 340*(y1*5+y + 340*(z1*9+z)));
        }
  }
  require(ids2 == expected2, "complete level-two compaction list");
  unsigned long long totalIndices = 0;
  unsigned vertices = 0, triangles = 0;
  for (unsigned id : expected2) {
    Origin o{id%340*3,id/340%340*3,id/(340*340)*7};
    Result expected = oracleBlock(o), actual;
    generatingBlock(o,actual);
    if (actual.vertices != expected.vertices || actual.triangles != expected.triangles)
      std::fprintf(stderr,"block %u origin %u %u %u: actual %u %u expected %u %u\n",
                   id,o.x,o.y,o.z,actual.vertices,actual.triangles,expected.vertices,expected.triangles);
    require(actual.vertices == expected.vertices && actual.triangles == expected.triangles,
            "every selected block's vertex and triangle counts");
    require(actual.indices == expected.indices, "every selected block's local triangle IDs");
    require(near(actual.cx,expected.cx,1e-3) && near(actual.cy,expected.cy,1e-3) &&
            near(actual.cz,expected.cz,1e-3) && near(actual.zp,expected.zp,1e-3),
            "every selected block's coordinates vs double interpolation");
    totalIndices += expected.indices + 3ull*expected.triangles*vertices;
    vertices += expected.vertices; triangles += expected.triangles;
  }
  Result actual;
  generatingTriangles(ids2,actual);
  require(actual.indices == totalIndices && actual.vertices == vertices && actual.triangles == triangles,
          "global vertex bases and triangle checksum");
  std::printf("Oracle: 256 cases; %zu level-one ranges; %zu level-two ranges; %zu selected blocks\n",
              mm1.size(),mm2.size(),ids2.size());
  std::printf("Oracle vertices: %u; triangles: %u; index checksum: %llu\n", vertices,triangles,totalIndices);
  std::printf("Serial coordinate sums: %.9g %.9g %.9g %.9g\n",actual.cx,actual.cy,actual.cz,actual.zp);
  std::puts("PASS independent geometric oracle");
}
