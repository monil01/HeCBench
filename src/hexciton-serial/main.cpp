// Copyright (c) 2015 Matthias Noack (ma.noack.pr@gmail.com)
// Distributed under the Boost Software License, Version 1.0. See LICENSE.
#include "utils.hpp"
#include <algorithm>
#include <stdexcept>

long benchmark(complex_t *sigma_in, complex_t *sigma_out, complex_t *hamiltonian,
    size_t size_sigma, size_t size_hamiltonian, complex_t *sigma_reference,
    complex_t *sigma_reference_transformed, const int dim, const int num,
    const int kernel_id, size_t vec_length,
    decltype(&transform_matrices_aos_to_aosoa) transformation_sigma,
    bool scale_hamiltonian,
    decltype(&transform_matrix_aos_to_soa) transformation_hamiltonian)
{
  initialise_hamiltonian(hamiltonian, dim);
  if (scale_hamiltonian) transform_matrix_scale_aos(hamiltonian, dim);
  if (transformation_hamiltonian) transformation_hamiltonian(hamiltonian, dim);
  std::fill(sigma_in, sigma_in + size_sigma, complex_t(0, 0));
  std::fill(sigma_out, sigma_out + size_sigma, complex_t(0, 0));
  initialise_sigma(sigma_in, sigma_out, dim, num);
  std::memcpy(sigma_reference_transformed, sigma_reference, size_sigma * sizeof(complex_t));
  if (transformation_sigma) {
    transformation_sigma(sigma_reference_transformed, dim, num, vec_length);
    transformation_sigma(sigma_in, dim, num, vec_length);
  }

  real_2_t *ham = nullptr, *sin = nullptr, *sout = nullptr;
  try {
    ham = static_cast<real_2_t*>(allocate_aligned(size_hamiltonian, sizeof(real_2_t)));
    sin = static_cast<real_2_t*>(allocate_aligned(size_sigma, sizeof(real_2_t)));
    sout = static_cast<real_2_t*>(allocate_aligned(size_sigma, sizeof(real_2_t)));
    for (size_t i = 0; i < size_hamiltonian; ++i)
      ham[i] = {hamiltonian[i].real(), hamiltonian[i].imag()};
    for (size_t i = 0; i < size_sigma; ++i)
      sin[i] = {sigma_in[i].real(), sigma_in[i].imag()};

    long total_time = 0;
    // Original source times ALL iterations; NUM_WARMUP is printed but unused.
    for (size_t iteration = 0; iteration < NUM_ITERATIONS; ++iteration) {
      // Original device update copies an immutable zero host buffer outside timing.
      std::fill(sout, sout + size_sigma, real_2_t{0, 0});
      auto start = std::chrono::steady_clock::now();
      run_kernel(kernel_id, num, dim, sin, sout, ham);
      auto end = std::chrono::steady_clock::now();
      total_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    }
    std::cout << "Total execution time of kernel " << look_up(kernel_id)
              << " : " << total_time * 1e-9 << " (s)" << std::endl;
    if (kernel_id > 0) {
      for (size_t i = 0; i < size_sigma; ++i) sigma_out[i] = {sout[i].x, sout[i].y};
      real_t deviation = compare_matrices(sigma_out, sigma_reference_transformed,
                                          dim, size_sigma / (dim * dim));
      std::cout << "Deviation of kernel " << look_up(kernel_id) << ": "
                << deviation << std::endl;
    } else {
      std::cout << "Deviation of kernel " << look_up(kernel_id) << "N/A";
    }
    std::cout << std::endl << std::endl;
    free(sin); free(sout); free(ham);
    return total_time;
  } catch (...) {
    free(sin); free(sout); free(ham);
    throw;
  }
}

int main(int argc, char *argv[])
{
  // Source has no argument parser; extra arguments remain ignored.
  (void)argc; (void)argv;
  if (DIM <= 0 || NUM <= 0 || NUM_ITERATIONS <= 0 || NUM_WARMUP < 0 ||
      (VEC_LENGTH != 2 && VEC_LENGTH != 4) || PACKAGES_PER_WG <= 0 ||
      NUM_SUB_GROUPS <= 0 || CHUNK_SIZE <= 0 || WARP_SIZE <= 0) {
    std::cerr << "Invalid compile-time benchmark configuration.\n";
    return 1;
  }
  print_compile_config(std::cout);
  const size_t dim = DIM, num = NUM;
  complex_t *hamiltonian = nullptr, *sigma_in = nullptr, *sigma_out = nullptr;
  complex_t *sigma_reference = nullptr, *sigma_reference_transformed = nullptr;
  try {
    const size_t size_hamiltonian = dim * dim;
    const size_t size_sigma = size_hamiltonian * matrix_capacity(num);
    hamiltonian = static_cast<complex_t*>(allocate_aligned(size_hamiltonian, sizeof(complex_t)));
    sigma_in = static_cast<complex_t*>(allocate_aligned(size_sigma, sizeof(complex_t)));
    sigma_out = static_cast<complex_t*>(allocate_aligned(size_sigma, sizeof(complex_t)));
    sigma_reference = static_cast<complex_t*>(allocate_aligned(size_sigma, sizeof(complex_t)));
    sigma_reference_transformed = static_cast<complex_t*>(allocate_aligned(size_sigma, sizeof(complex_t)));
    initialise_hamiltonian(hamiltonian, dim);
    initialise_sigma(sigma_in, sigma_out, dim, num);
    commutator_reference(sigma_in, sigma_out, hamiltonian, dim, num);
    std::memcpy(sigma_reference, sigma_out, size_sigma * sizeof(complex_t));

    long ktime = 0;
    for (int id = 0; id <= 24; ++id) {
      const bool soa = id >= 4 && id <= 23;
      const size_t width = id == 24 ? 2 : (id <= 15 ? VEC_LENGTH_AUTO : VEC_LENGTH);
      ktime += benchmark(sigma_in, sigma_out, hamiltonian, size_sigma, size_hamiltonian,
          sigma_reference, sigma_reference_transformed, dim, num, id, width,
          soa ? &transform_matrices_aos_to_aosoa : NO_TRANSFORM, id >= 3,
          soa ? &transform_matrix_aos_to_soa : NO_TRANSFORM);
    }
    printf("Total kernel time for all benchmarks %lf (s)\n", ktime * 1e-9);
    free(hamiltonian); free(sigma_in); free(sigma_out);
    free(sigma_reference); free(sigma_reference_transformed);
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "Error: " << error.what() << '\n';
    free(hamiltonian); free(sigma_in); free(sigma_out);
    free(sigma_reference); free(sigma_reference_transformed);
    return 1;
  }
}
