// Independent high-precision math and grid topology, plus separately staged
// CUDA-source host reference. Native OMP/CUDA has no numerical self-check;
// math uses the runbook fallback, source FP32 agreement is exact bytes.
#define main benchmark_main
#include "main.cpp"
#undef main
#include "source_reference.h"
#include <vector>
#include <limits>
#include <algorithm>

static_assert(sizeof(fp) == 4 && NUMBER_PAR_PER_BOX == 100, "original FP32/100 particles");

static bool same_source(const std::vector<FOUR_VECTOR> &actual,
                        const std::vector<FOUR_VECTOR> &reference) {
  for (size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i].v) || !std::isfinite(actual[i].x) ||
        !std::isfinite(actual[i].y) || !std::isfinite(actual[i].z) ||
        memcmp(&actual[i], &reference[i], sizeof(FOUR_VECTOR))) return false;
  }
  return true;
}

static bool verify_topology(int side, const std::vector<box_str> &boxes) {
  long directed = 0;
  for (size_t b = 0; b < boxes.size(); ++b) {
    int x = b % side, y = (b / side) % side, z = b / (side * side);
    if (boxes[b].number != (int)b || boxes[b].offset != (long)b * 100 ||
        boxes[b].x != x || boxes[b].y != y || boxes[b].z != z) return false;
    std::vector<int> expected, actual;
    for (int other = 0; other < int(boxes.size()); ++other) {
      int ox = other % side, oy = (other / side) % side, oz = other / (side * side);
      if (other != int(b) && std::abs(x-ox) <= 1 && std::abs(y-oy) <= 1 && std::abs(z-oz) <= 1)
        expected.push_back(other);
    }
    if (boxes[b].nn != int(expected.size())) return false;
    for (int k = 0; k < boxes[b].nn; ++k) {
      const nei_str &neighbor = boxes[b].nei[k];
      if (neighbor.number < 0 || neighbor.number >= int(boxes.size()) ||
          neighbor.offset != (long)neighbor.number * 100 ||
          neighbor.x != neighbor.number % side ||
          neighbor.y != (neighbor.number / side) % side ||
          neighbor.z != neighbor.number / (side * side)) return false;
      actual.push_back(neighbor.number);
    }
    std::sort(actual.begin(), actual.end());
    if (actual != expected) return false;
    directed += 1 + boxes[b].nn;
  }
  return directed == (3L * side - 2) * (3L * side - 2) * (3L * side - 2);
}

// Independent oracle enumerates source grid cells geometrically, not through
// production neighbor metadata, and evaluates the true analytic force with
// long-double arithmetic. v is an independent input, not a norm of xyz.
static void math_oracle(int side, const std::vector<FOUR_VECTOR> &rv,
                        const std::vector<fp> &q, fp alpha,
                        std::vector<long double> &expected) {
  for (size_t target = 0; target < rv.size(); ++target) {
    int home = target / 100;
    int x = home % side, y = (home / side) % side, z = home / (side * side);
    long double potential = 0, gradient[3] = {};
    const FOUR_VECTOR &A = rv[target];
    for (int other = 0; other < side * side * side; ++other) {
      int ox = other % side, oy = (other / side) % side, oz = other / (side * side);
      if (std::abs(x-ox) > 1 || std::abs(y-oy) > 1 || std::abs(z-oz) > 1) continue;
      for (int j = 0; j < 100; ++j) {
        const FOUR_VECTOR &B = rv[other*100+j];
        long double ax = A.x, ay = A.y, az = A.z;
        long double bx = B.x, by = B.y, bz = B.z;
        long double separation = static_cast<long double>(A.v) + B.v - ax*bx - ay*by - az*bz;
        long double charge_weight = q[other*100+j] * std::exp(-2.L * alpha * alpha * separation);
        potential += charge_weight;
        gradient[0] += 2.L * charge_weight * (ax-bx);
        gradient[1] += 2.L * charge_weight * (ay-by);
        gradient[2] += 2.L * charge_weight * (az-bz);
      }
    }
    expected[4*target] = potential;
    for (int d = 0; d < 3; ++d) expected[4*target+d+1] = gradient[d];
  }
}

static bool case_check(int side, int pattern, unsigned long &checked,
                        long double &worst_absolute, long double &worst_scaled) {
  int count = side * side * side * 100;
  std::vector<box_str> boxes(count / 100);
  std::vector<FOUR_VECTOR> rv(count), actual(count), source(count);
  std::vector<fp> q(count);
  initialize_boxes(side, boxes.data());
  initialize_particles(count, rv.data(), q.data(), actual.data());
  if (!verify_topology(side, boxes)) { printf("FAIL topology side=%d\n", side); return false; }
  fp alpha = 0.5f;
  if (pattern == 1) for (fp &charge : q) charge = 0;
  if (pattern == 2) alpha = 0;
  if (pattern == 3) {
    for (int i = 0; i < count; ++i) {
      rv[i].v = (i % 13 - 6) / 17.f;
      rv[i].x = (i % 17 - 8) / 23.f;
      rv[i].y = (i % 19 - 9) / 29.f;
      rv[i].z = (i % 23 - 11) / 31.f;
      q[i] = (i % 11 - 5) / 13.f;
    }
    alpha = 0.9f;
  }
  if (pattern == 4) {
    std::fill(q.begin(), q.end(), 0);
    q[0] = 0.75f; q[count-1] = -0.25f;
  }
  compute_forces(boxes.size(), boxes.data(), rv.data(), q.data(), actual.data(), alpha);
  source_phase_reference(boxes.size(), boxes.data(), rv.data(), q.data(), source.data(), alpha);
  if (!same_source(actual, source)) { printf("FAIL source side=%d pattern=%d\n", side, pattern); return false; }
  std::vector<long double> expected(4 * count);
  math_oracle(side, rv, q, alpha, expected);
  for (int i = 0; i < count; ++i) {
    const fp fields[] = {actual[i].v, actual[i].x, actual[i].y, actual[i].z};
    for (int d = 0; d < 4; ++d) {
      long double error = std::fabs(static_cast<long double>(fields[d]) - expected[4*i+d]);
      long double scale = std::max(1.L, std::fabs(expected[4*i+d]));
      if (error > worst_absolute) worst_absolute = error;
      if (error / scale > worst_scaled) worst_scaled = error / scale;
      ++checked;
      if (!std::isfinite(fields[d]) || error > 1e-3L * scale) {
        printf("FAIL math side=%d pattern=%d particle=%d component=%d error=%.9Lg\n", side, pattern, i, d, error);
        return false;
      }
    }
  }
  if (pattern == 1)
    for (const FOUR_VECTOR &value : actual) if (value.v || value.x || value.y || value.z) return false;
  source.back().z += 1;
  if (same_source(actual, source)) { puts("FAIL missed final component mutation"); return false; }
  source.back().z = NAN;
  if (same_source(actual, source)) return false;
  printf("PASS independent force math/source/topology side=%d pattern=%d components=%d\n", side, pattern, 4*count);
  return true;
}

static int full_source() {
  const int side = 30, count = 2700000;
  std::vector<box_str> boxes(27000);
  std::vector<FOUR_VECTOR> rv(count), actual(count), reference(count);
  std::vector<fp> q(count);
  initialize_boxes(side, boxes.data());
  initialize_particles(count, rv.data(), q.data(), actual.data());
  // Full topology identity via independently counted clipped axis neighbors.
  long directed = 0;
  for (int b = 0; b < 27000; ++b) {
    int x = b % 30, y = (b / 30) % 30, z = b / 900;
    int nx = 1 + (x>0) + (x<29), ny = 1 + (y>0) + (y<29), nz = 1 + (z>0) + (z<29);
    if (boxes[b].nn + 1 != nx*ny*nz || boxes[b].offset != b*100L) return 1;
    directed += boxes[b].nn + 1;
  }
  if (directed != 681472) return 1;
  compute_forces(27000, boxes.data(), rv.data(), q.data(), actual.data(), 0.5f);
  source_phase_reference(27000, boxes.data(), rv.data(), q.data(), reference.data(), 0.5f);
  if (!same_source(actual, reference)) { puts("FAIL original full-source FP32 force agreement"); return 1; }
  FILE *file = fopen("source_result.txt", "w");
  if (!file) return 1;
  for (const FOUR_VECTOR &value : reference)
    fprintf(file, "%f, %f, %f, %f\n", value.v, value.x, value.y, value.z);
  fclose(file);
  printf("PASS full source-phase reference: 27000 boxes, 2700000 particles, 6814720000 pairs, all10800000 force components byte-exact\n");
  return 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && strcmp(argv[1], "--full-source") == 0) return full_source();
  unsigned long checked = 0;
  long double worst_absolute = 0, worst_scaled = 0;
  for (int side : {1,2,3,5})
    if (!case_check(side, 0, checked, worst_absolute, worst_scaled)) return 1;
  for (int pattern = 1; pattern <= 4; ++pattern)
    if (!case_check(3, pattern, checked, worst_absolute, worst_scaled)) return 1;
  printf("PASS independent force oracle: %lu components; max_abs=%.9Lg max_scaled=%.9Lg; exact source bytes and runbook math bound1e-3*max(1,abs(expected))\n",
         checked, worst_absolute, worst_scaled);
  return 0;
}
