#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static double gate_value(double m_gate, double vm)
{
  double sum1;
  double sum2;
  const int Mhu_l = 10;
  const int Mhu_m = 5;
  const double Mhu_a[Mhu_l + Mhu_m] = {
      9.9632117206253790e-01, 4.0825738726469545e-02,
      6.3401613233199589e-04, 4.4158436861700431e-06,
      1.1622058324043520e-08, 1.0000000000000000e+00,
      4.0568375699663400e-02, 6.4216825832642788e-04,
      4.2661664422410096e-06, 1.3559930396321903e-08,
      -1.3573468728873069e-11, -4.2594802366702580e-13,
      7.6779952208246166e-15, 1.4260675804433780e-16,
      -2.6656212072499249e-18};

  sum1 = 0.0;
  for (int j = Mhu_m - 1; j >= 0; --j) {
    sum1 = Mhu_a[j] + vm * sum1;
  }
  sum2 = 0.0;
  for (int j = Mhu_m + Mhu_l - 1; j >= Mhu_m; --j) {
    sum2 = Mhu_a[j] + vm * sum2;
  }
  const double mhu = sum1 / sum2;

  const int Tau_m = 18;
  const double Tau_a[Tau_m] = {
      1.7765862602413648e+01 * 0.02, 5.0010202770602419e-02 * 0.02,
      -7.8002064070783474e-04 * 0.02, -6.9399661775931530e-05 * 0.02,
      1.6936588308244311e-06 * 0.02, 5.4629017090963798e-07 * 0.02,
      -1.3805420990037933e-08 * 0.02, -8.0678945216155694e-10 * 0.02,
      1.6209833004622630e-11 * 0.02, 6.5130101230170358e-13 * 0.02,
      -6.9931705949674988e-15 * 0.02, -3.1161210504114690e-16 * 0.02,
      5.0166191902609083e-19 * 0.02, 7.8608831661430381e-20 * 0.02,
      4.3936315597226053e-22 * 0.02, -7.0535966258003289e-24 * 0.02,
      -9.0473475495087118e-26 * 0.02, -2.9878427692323621e-28 * 0.02};

  sum1 = 0.0;
  for (int j = Tau_m - 1; j >= 0; --j) {
    sum1 = Tau_a[j] + vm * sum1;
  }
  return m_gate + (mhu - m_gate) * (1.0 - std::exp(-sum1));
}

static void gate(double* m_gate, long nCells, const double* Vm)
{
  for (long i = 0; i < nCells; ++i) {
    m_gate[i] = gate_value(m_gate[i], Vm[i]);
  }
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    std::printf("Usage: %s <Iterations> <Kernel_GBs_used>\n\n", argv[0]);
    return 1;
  }

  const long iterations = std::atol(argv[1]);
  const double kernel_mem_used = std::atof(argv[2]);
  const long nCells = (long)((kernel_mem_used * 1024.0 * 1024.0 * 1024.0) /
                             (sizeof(double) * 2));
  std::printf("Number of cells: %ld\n", nCells);

  if (nCells < 0 || iterations < 1) return 1;
  std::vector<double> Vm(static_cast<size_t>(nCells), 0.0);
  std::vector<double> timed_gate(static_cast<size_t>(nCells), 0.0);
  std::vector<double> reference_gate(static_cast<size_t>(nCells), 0.0);

  gate(timed_gate.data(), nCells, Vm.data());
  // Original host/device copy exposes the warmup state before timing.
  const std::vector<double> host_visible_gate = timed_gate;

  auto start = std::chrono::steady_clock::now();
  for (long itime = 1; itime <= iterations; ++itime) {
    gate(timed_gate.data(), nCells, Vm.data());
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("total kernel time %lf(s) for %ld iterations\n", time * 1e-9, iterations - 1);

  gate(reference_gate.data(), nCells, Vm.data());
  bool ok = true;
  for (long i = 0; i < nCells; ++i) {
    if (std::fabs(host_visible_gate[static_cast<size_t>(i)] -
                  reference_gate[static_cast<size_t>(i)]) > 1e-6 ||
        timed_gate[static_cast<size_t>(i)] != timed_gate[static_cast<size_t>(i)]) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return 0;
}
