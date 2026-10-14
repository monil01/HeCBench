// Independent direct tensor-contraction oracle. Production uses staged FP64
// sweeps; expected values use full tensor sums and long-double accumulation.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <vector>
#include <limits>

static void tensor_oracle(int elements, const double *vgeo, const double *geometry,
                          const double *D, const double *I, const double *input,
                          long double *output) {
  const int offset = elements * 512;
  const int ids[3][3] = {{0, 1, 7}, {2, 3, 8}, {9, 10, 11}};
  std::vector<long double> velocity(3 * 4096), flux(3 * 4096);
  for (int element = 0; element < elements; ++element) {
    for (int k = 0; k < 16; ++k)
    for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 16; ++i) {
      long double sum[3] = {};
      for (int c = 0; c < 8; ++c)
      for (int b = 0; b < 8; ++b)
      for (int a = 0; a < 8; ++a) {
        long double weight = static_cast<long double>(I[a * 16 + i]) *
                             I[b * 16 + j] * I[c * 16 + k];
        int source = element * 512 + c * 64 + b * 8 + a;
        for (int field = 0; field < 3; ++field)
          sum[field] += weight * input[field * offset + source];
      }
      int node = k * 256 + j * 16 + i;
      for (int field = 0; field < 3; ++field)
        velocity[field * 4096 + node] = sum[field];
    }
    for (int k = 0; k < 16; ++k)
    for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 16; ++i) {
      int node = k * 256 + j * 16 + i;
      int base = element * 4096 * 12 + node;
      long double hat[3] = {};
      for (int axis = 0; axis < 3; ++axis) {
        for (int field = 0; field < 3; ++field)
          hat[axis] += velocity[field * 4096 + node] * geometry[base + ids[axis][field] * 4096];
        hat[axis] *= geometry[base + 5 * 4096];
      }
      for (int field = 0; field < 3; ++field) {
        long double derivative[3] = {};
        for (int n = 0; n < 16; ++n) {
          derivative[0] += D[i * 16 + n] * velocity[field * 4096 + k * 256 + j * 16 + n];
          derivative[1] += D[j * 16 + n] * velocity[field * 4096 + k * 256 + n * 16 + i];
          derivative[2] += D[k * 16 + n] * velocity[field * 4096 + n * 256 + j * 16 + i];
        }
        flux[field * 4096 + node] = hat[0] * derivative[0] + hat[1] * derivative[1] + hat[2] * derivative[2];
      }
    }
    // CUDA projects all 16 t nodes, but only the first eight r/s nodes.
    for (int c = 0; c < 8; ++c)
    for (int b = 0; b < 8; ++b)
    for (int a = 0; a < 8; ++a) {
      long double sum[3] = {};
      for (int k = 0; k < 16; ++k)
      for (int j = 0; j < 8; ++j)
      for (int i = 0; i < 8; ++i) {
        long double weight = static_cast<long double>(I[a * 16 + i]) *
                             I[b * 16 + j] * I[c * 16 + k];
        for (int field = 0; field < 3; ++field)
          sum[field] += weight * flux[field * 4096 + k * 256 + j * 16 + i];
      }
      int node = c * 64 + b * 8 + a;
      for (int field = 0; field < 3; ++field)
        output[field * offset + element * 512 + node] =
            vgeo[element * 512 * 12 + 6 * 512 + node] * sum[field];
    }
  }
}

static bool validate_case(int pattern, int elements, unsigned long &checked,
                          long double &worst) {
  int offset = elements * 512;
  std::vector<double> vgeo(elements * 512 * 12), geometry(elements * 4096 * 12),
                      D(3 * 4096 * elements), I(512 * 4096), input(3 * offset),
                      actual(3 * offset), source(3 * offset);
  srand48(123);
  for (double &x : vgeo) x = drand48();
  for (double &x : geometry) x = drand48();
  for (double &x : D) x = drand48();
  for (double &x : I) x = drand48();
  for (double &x : input) x = drand48();
  if (pattern == 1) {
    // Signed, asymmetric, nonuniform matrices, fields, and per-element geometry.
    for (unsigned i = 0; i < input.size(); ++i) input[i] = (int(i % 29) - 14) / 17.0;
    for (unsigned i = 0; i < geometry.size(); ++i) geometry[i] = (int(i % 31) - 15) / 19.0;
    for (unsigned i = 0; i < vgeo.size(); ++i) vgeo[i] = (int(i % 23) - 11) / 13.0;
    for (unsigned i = 0; i < D.size(); ++i) D[i] = (int(i % 17) - 8) / 11.0;
    for (unsigned i = 0; i < I.size(); ++i) I[i] = (int(i % 19) - 9) / 13.0;
  }
  if (pattern == 2) {
    // Zero velocity must produce zero across all stages and fields.
    for (double &x : input) x = 0;
  }
  if (pattern == 3) {
    // Nonzero velocity with zero derivative matrix must also produce zero.
    for (double &x : D) x = 0;
  }
  if (pattern == 4) {
    // Independent fields and distinct r/s/t dependence catch mixed components.
    for (int field = 0; field < 3; ++field)
    for (int e = 0; e < elements; ++e)
    for (int c = 0; c < 8; ++c)
    for (int b = 0; b < 8; ++b)
    for (int a = 0; a < 8; ++a)
      input[field * offset + e * 512 + c * 64 + b * 8 + a] =
          (field + 1) * (a + 2 * b + 3 * c + e + 1) / 64.0;
  }
  std::vector<long double> expected(3 * offset);
  tensor_oracle(elements, vgeo.data(), geometry.data(), D.data(), I.data(), input.data(), expected.data());
  advection(elements, vgeo.data(), geometry.data(), D.data(), I.data(), offset, input.data(), actual.data());
  reference(elements, vgeo.data(), geometry.data(), D.data(), I.data(), offset, input.data(), source.data());
  for (int i = 0; i < 3 * offset; ++i) {
    long double error = std::fabs(static_cast<long double>(actual[i]) - expected[i]);
    if (error > worst) worst = error;
    ++checked;
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) ||
        error > 1e-4L || std::fabs(static_cast<long double>(source[i]) - expected[i]) > 1e-4L) {
      std::printf("FAIL oracle pattern=%d index=%d actual=%.17g expected=%.21Lg error=%.9Lg\n",
                  pattern, i, actual[i], expected[i], error);
      return false;
    }
  }
  // Same immutable input on a second sweep: repeats are computations, not steps.
  advection(elements, vgeo.data(), geometry.data(), D.data(), I.data(), offset, input.data(), source.data());
  if (actual != source) { std::puts("FAIL repeat semantics"); return false; }
  if (native_equal(actual.back() + 1.0, actual.back())) {
    std::puts("FAIL native mismatch injection"); return false;
  }
  std::printf("PASS oracle pattern=%d elements=%d outputs=%d\n", pattern, elements, 3 * offset);
  return true;
}

int main() {
  unsigned long checked = 0;
  long double worst = 0;
  for (int pattern = 0; pattern < 5; ++pattern)
    if (!validate_case(pattern, pattern == 1 ? 3 : 2, checked, worst)) return 1;
  if (!native_equal(0, 1e-4) || native_equal(0, std::nextafter(1e-4, INFINITY)) ||
      native_equal(NAN, 0) || native_equal(INFINITY, INFINITY)) {
    std::puts("FAIL native tolerance/finite checks"); return 1;
  }
  std::printf("PASS independent direct tensor oracle: %lu FP64 outputs, max absolute error %.9Lg, tolerance 1e-4\n", checked, worst);
  return 0;
}
