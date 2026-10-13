#include "voxelization.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <random>
#include <stdexcept>
#include <string>

static uint16_t numeric_half(float x) {
  const uint16_t sign = std::signbit(x) ? 0x8000 : 0;
  if (std::isnan(x)) return 0x7fff;
  const double a = std::fabs(static_cast<double>(x));
  if (std::isinf(x) || a >= 65520.0) return sign | 0x7c00;
  if (a < std::ldexp(1.0, -14))
    return static_cast<uint16_t>(sign | static_cast<unsigned>(std::nearbyint(std::ldexp(a,24))));
  int e = 0;
  std::frexp(a, &e);
  unsigned significand = static_cast<unsigned>(std::nearbyint(std::ldexp(a,11-e)));
  if (significand == 2048) { significand = 1024; ++e; }
  return static_cast<uint16_t>(sign | ((e+14) << 10) | (significand-1024));
}

static float decode_half(uint16_t bits) {
  const unsigned exponent = (bits >> 10) & 31;
  const unsigned fraction = bits & 1023;
  float value;
  if (exponent == 31) value = fraction ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
  else if (!exponent) value = std::ldexp(static_cast<float>(fraction), -24);
  else value = std::ldexp(1.0f + fraction/1024.0f, static_cast<int>(exponent)-15);
  return bits & 0x8000 ? -value : value;
}

struct Group {
  uint32_t id = 0;
  uint32_t count = 0;
  std::vector<std::array<float, 5>> saved;
};

// Independent sorted-map grouping: no production hash, coordinate helper,
// scatter routine, mean routine, or half conversion is called by this oracle.
static void check_case(const std::vector<float>& points, int repeat, const char* label) {
  std::map<std::array<int, 3>, Group> groups;
  uint32_t next_id = 0;
  for (int r = 0; r < repeat; ++r) {
    for (size_t i = 0; i < points.size(); i += 5) {
      const float* p = points.data()+i;
      const float translated[3] = {p[0]+54.0f, p[1]+54.0f, p[2]+5.0f};
      const float scaled[3] = {translated[0]/0.075f, translated[1]/0.075f, translated[2]/0.2f};
      std::array<int,3> xyz;
      bool valid = true;
      for (int axis = 0; axis < 3; ++axis) {
        const float floored = std::floor(scaled[axis]);
        if (!(floored >= 0 && floored < (axis == 2 ? 40 : 1440))) valid = false;
        else xyz[axis] = static_cast<int>(floored);
      }
      if (!valid) continue;
      auto inserted = groups.emplace(xyz, Group{});
      if (inserted.second) inserted.first->second.id = next_id++;
      Group& group = inserted.first->second;
      if (p[0] < -54 || p[0] >= 54 || p[1] < -54 || p[1] >= 54 || p[2] < -5 || p[2] >= 3) continue;
      const auto old = group.count++;
      if (old < 10) group.saved.push_back({p[0],p[1],p[2],p[3],p[4]});
    }
  }
  VoxelState state(points.size()/5);
  for (int r = 0; r < repeat; ++r) voxelization_pass(points, state);
  if (state.valid_num != groups.size()) throw std::runtime_error(std::string(label)+": group count mismatch");
  for (const auto& entry : groups) {
    const auto& xyz = entry.first;
    const Group& group = entry.second;
    if (state.counts[group.id] != group.count) throw std::runtime_error("pre-clamp count mismatch");
    for (int axis = 0; axis < 3; ++axis)
      if (state.indices[group.id*4+axis+1] != static_cast<unsigned>(xyz[axis]))
        throw std::runtime_error("coordinate order mismatch");
    for (size_t p = 0; p < group.saved.size(); ++p)
      for (unsigned f = 0; f < 5; ++f) {
        const float actual = state.temporary[(static_cast<size_t>(group.id)*10+p)*5+f];
        const float want = group.saved[p][f];
        if (actual != want && !(std::isnan(actual) && std::isnan(want))) throw std::runtime_error("saved feature mismatch");
      }
  }
  for (int r = 0; r < repeat; ++r) feature_extraction_pass(state);
  for (auto& entry : groups) {
    Group& group = entry.second;
    const unsigned used = std::min(group.count, uint32_t(10));
    std::array<float,5> first = group.saved.empty() ? std::array<float,5>{NAN,NAN,NAN,NAN,NAN} : group.saved.front();
    // CUDA mutates the first point after each extraction; retain sequential
    // float additions (float precision, no re-associated double reduction).
    for (int r = 0; r < repeat; ++r)
      for (unsigned f = 0; f < 5; ++f) {
        float sum = first[f];
        for (unsigned p = 1; p < used; ++p) sum += group.saved[p][f];
        first[f] = sum / used;
      }
    if (state.counts[group.id] != used) throw std::runtime_error("clamped count mismatch");
    for (unsigned f = 0; f < 5; ++f) {
      const uint16_t want = numeric_half(first[f]);
      const uint16_t actual = state.half_features[group.id*5+f];
      if (actual != want) throw std::runtime_error(std::string(label)+": half feature mismatch");
    }
  }
  std::printf("PASS %s points=%zu repeats=%d voxels=%u all counts/coordinates/capped points/half features exact\n",
              label, points.size()/5, repeat, state.valid_num);
}

static void append(std::vector<float>& points, float x, float y, float z, float a, float b) {
  points.insert(points.end(), {x,y,z,a,b});
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  std::mt19937 rng(20261013);
  std::vector<float> golden{1.01f,2.01f,0.01f,1.0f,2.0f, 1.01f,2.01f,0.01f,3.0f,6.0f};
  VoxelState golden_state(2);
  voxelization_pass(golden,golden_state);
  voxelization_pass(golden,golden_state);
  feature_extraction_pass(golden_state);
  feature_extraction_pass(golden_state);
  // Repeated scatters save A,B,A,B, then means overwrite A twice:
  // (1+3+1+3)/4=2; (2+3+1+3)/4=2.25, and likewise 4.5.
  if (golden_state.valid_num != 1 || golden_state.counts[0] != 4 ||
      golden_state.half_features[3] != 0x4080 || golden_state.half_features[4] != 0x4480)
    throw std::runtime_error("hand-calculated repeated-mean/counter mismatch");
  std::printf("PASS hand-calculated repeat=2 features: 2.25 and 4.5, exact half bits 4080/4480\n");
  size_t half_checks = 0;
  for (unsigned bits = 0; bits < 65536; ++bits) {
    float value = decode_half(static_cast<uint16_t>(bits));
    if (float_to_half(value) != numeric_half(value)) throw std::runtime_error("half exact-value conversion mismatch");
    ++half_checks;
    if (bits < 0x7bff) {
      const float high = decode_half(static_cast<uint16_t>(bits+1));
      const float middle = (value + high) / 2;
      for (float x : {middle, std::nextafter(middle, value), std::nextafter(middle, high)})
        for (float signed_x : {x,-x}) {
          if (float_to_half(signed_x) != numeric_half(signed_x)) throw std::runtime_error("half midpoint conversion mismatch");
          ++half_checks;
        }
    }
  }
  for (int i = 0; i < 100000; ++i) {
    const uint32_t bits = rng();
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    if (float_to_half(x) != numeric_half(x)) throw std::runtime_error("half random conversion mismatch");
    ++half_checks;
  }
  std::printf("PASS binary16 conversion: %zu independent numerical checks\n", half_checks);
  std::vector<float> fixture;
  append(fixture,-54,-54,-5,1,2);
  append(fixture,0,0,0,4,8);
  append(fixture,54,0,0,9,9);
  append(fixture,0,54,0,9,9);
  append(fixture,0,0,3,9,9);
  append(fixture,-55,0,0,9,9);
  append(fixture,NAN,0,0,9,9);
  append(fixture,INFINITY,0,0,9,9);
  append(fixture,std::nextafter(54.0f,0.0f),0,0,1,2);
  append(fixture,0,std::nextafter(54.0f,0.0f),0,1,2);
  for (int i = 0; i < 15; ++i) append(fixture,1.01f,2.01f,0.01f,static_cast<float>(i),-static_cast<float>(i));
  for (int r : {1,2,7,100,100000}) check_case(fixture,r,"smoke-boundaries-caps");
  check_case({},1,"empty");
  std::vector<float> invalid;
  append(invalid,100,0,0,0,0);
  check_case(invalid,3,"all-outside");
  for (int trial = 0; trial < 12; ++trial) {
    std::vector<float> points;
    for (int i = 0; i < 250+trial*71; ++i)
      append(points,static_cast<int>(rng()%120)-60.0f,
                    static_cast<int>(rng()%120)-60.0f,
                    (static_cast<int>(rng()%120)-60)/10.0f,
                    (static_cast<int>(rng()%1000)-500)/8.0f,
                    (static_cast<int>(rng()%1000)-500)/8.0f);
    check_case(points,1+trial%4,"random");
  }
  std::ofstream out(argv[1],std::ios::binary);
  out.write(reinterpret_cast<const char*>(fixture.data()),fixture.size()*sizeof(float));
  if (!out) throw std::runtime_error("smoke fixture write failed");
  out.close();
  if (load_points(argv[1]).size() != fixture.size()) throw std::runtime_error("point file round-trip failed");
  for (int i = 2; i < argc; ++i) check_case(load_points(argv[i]),1,argv[i]);
  std::printf("ALL ACCURACY CHECKS PASS; standard clouds checked at repeat=1 only, not standard repeat=100000\n");
}
