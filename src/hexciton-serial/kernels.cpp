// Copyright (c) 2015 Matthias Noack (ma.noack.pr@gmail.com)
// Distributed under the Boost Software License, Version 1.0. See LICENSE.
// Literal OMP variant bodies; manual-vector components expanded into scalar lanes.
#include "utils.hpp"
#include <stdexcept>

// Scalar realization of complete logical teams and source shared-memory phases.
void run_chunked_kernel(const int num, const real_2_t *input,
                        real_2_t *output, const real_2_t *hamiltonian)
{
  const int cells = DIM * DIM;
  const int padded_cells = (cells + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
  const int team_matrices = NUM_SUB_GROUPS * CHUNK_SIZE;
  const int teams = num / team_matrices + (num % team_matrices != 0);
  for (int team = 0; team < teams; ++team) {
    real_t ham_real[cells], ham_imag[cells];
    real_t sigma_real[2][NUM_SUB_GROUPS][cells];
    real_t sigma_imag[2][NUM_SUB_GROUPS][cells];
    real_t result_real[2][NUM_SUB_GROUPS][cells];
    real_t result_imag[2][NUM_SUB_GROUPS][cells];

    // Only source subgroup zero loads H, covering every valid logical lane.
    for (int ij = 0; ij < padded_cells; ++ij) if (ij < cells) {
      ham_real[ij] = hamiltonian[ij].x;
      ham_imag[ij] = hamiltonian[ij].y;
    }
    for (int offset = 0; offset < CHUNK_SIZE; offset += 2) {
      // Complete all subgroup/pair loads and output prefetches before computing.
      for (int subgroup = 0; subgroup < NUM_SUB_GROUPS; ++subgroup)
        for (int pair = 0; pair < 2; ++pair) {
          const int m = team * team_matrices + subgroup * CHUNK_SIZE + offset + pair;
          if (offset + pair >= CHUNK_SIZE || m >= num) continue;
          for (int ij = 0; ij < padded_cells; ++ij) if (ij < cells) {
            sigma_real[pair][subgroup][ij] = input[m * cells + ij].x;
            sigma_imag[pair][subgroup][ij] = input[m * cells + ij].y;
            result_real[pair][subgroup][ij] = output[m * cells + ij].x;
            result_imag[pair][subgroup][ij] = output[m * cells + ij].y;
          }
        }
      // Source barrier: every shared input element is now defined.
      for (int subgroup = 0; subgroup < NUM_SUB_GROUPS; ++subgroup)
        for (int ij = 0; ij < padded_cells; ++ij) if (ij < cells) {
          const int i = ij / DIM, j = ij % DIM;
          for (int pair = 0; pair < 2; ++pair) {
            const int m = team * team_matrices + subgroup * CHUNK_SIZE + offset + pair;
            if (offset + pair >= CHUNK_SIZE || m >= num) continue;
            real_t re = result_real[pair][subgroup][ij];
            real_t im = result_imag[pair][subgroup][ij];
            for (int k = 0; k < DIM; ++k) {
              const int ik = i * DIM + k, kj = k * DIM + j;
              re += ham_real[ik] * sigma_imag[pair][subgroup][kj];
              re += ham_imag[ik] * sigma_real[pair][subgroup][kj];
              im -= ham_real[ik] * sigma_real[pair][subgroup][kj];
              im += ham_imag[ik] * sigma_imag[pair][subgroup][kj];
              re -= ham_real[kj] * sigma_imag[pair][subgroup][ik];
              re -= ham_imag[kj] * sigma_real[pair][subgroup][ik];
              im += ham_real[kj] * sigma_real[pair][subgroup][ik];
              im -= ham_imag[kj] * sigma_imag[pair][subgroup][ik];
            }
            output[m * cells + ij] = {re, im};
          }
        }
      // Next load phase starts only after all source stores have completed.
    }
  }
}

void run_kernel(const int kernel_id, const int num, const int dim,
                const real_2_t *sin, real_2_t *sout, const real_2_t *ham)
{
  switch (kernel_id) {
      case 0:  {
        for (int gid = 0; gid < num; gid++) {}

        break;
      }

      case 1: {
        const real_2_t* __restrict sigma_in = sin;
              real_2_t* __restrict sigma_out = sout;
        const real_2_t* __restrict hamiltonian = ham;

        for (int gid = 0; gid < num; gid++) {
            int sigma_id = gid * dim * dim;
            for (int i = 0; i < dim; ++i) {
              for (int j = 0; j < dim; ++j) {
                real_2_t tmp;
                tmp.x = 0.0;
                tmp.y = 0.0;
                for (int k = 0; k < dim; ++k) {
                  // z=(x,y), w=(u,v)  z*w = (xu-yv, xv+yu)
                  tmp.x += (hamiltonian[i * dim + k].x * sigma_in[sigma_id + k * dim + j].x - 
                            sigma_in[sigma_id + i * dim + k].x * hamiltonian[k * dim + j].x);
                  tmp.x -= (hamiltonian[i * dim + k].y * sigma_in[sigma_id + k * dim + j].y - 
                            sigma_in[sigma_id + i * dim + k].y * hamiltonian[k * dim + j].y);
                  tmp.y += (hamiltonian[i * dim + k].x * sigma_in[sigma_id + k * dim + j].y - 
                            sigma_in[sigma_id + i * dim + k].x * hamiltonian[k * dim + j].y);
                  tmp.y += (hamiltonian[i * dim + k].y * sigma_in[sigma_id + k * dim + j].x -
                            sigma_in[sigma_id + i * dim + k].y * hamiltonian[k * dim + j].x);
                }
                // multiply with -i * dt / hbar
                sigma_out[sigma_id + i * dim + j].x += hdt * tmp.y;
                sigma_out[sigma_id + i * dim + j].y -= hdt * tmp.x;
              }
            }
          }

        break;
      }

      case 2: {
        #define sigma_real(i, j) (sigma_id + 2 * ((i) * dim + (j)))
        #define sigma_imag(i, j) (sigma_id + 2 * ((i) * dim + (j)) + 1)
        
        #define ham_real(i, j) (2 * ((i) * dim + (j)))
        #define ham_imag(i, j) (2 * ((i) * dim + (j)) + 1)

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          int sigma_id = gid * dim * dim * 2;
          for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
              real_t tmp_real = 0.0;
              real_t tmp_imag = 0.0;
              for (int k = 0; k < dim; ++k) {
                tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                tmp_real -= hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_real += sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_imag += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)]; 
                tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
              // multiply with -i dt/hbar
              sigma_out[sigma_real(i, j)] += hdt * tmp_imag;
              sigma_out[sigma_imag(i, j)] -= hdt * tmp_real;
            }
          }
        }
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 3: {
        #define sigma_real(i, j) (sigma_id + 2 * ((i) * dim + (j)))
        #define sigma_imag(i, j) (sigma_id + 2 * ((i) * dim + (j)) + 1)
        #define ham_real(i, j) (2 * ((i) * dim + (j)))
        #define ham_imag(i, j) (2 * ((i) * dim + (j)) + 1)

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          int sigma_id = gid * dim * dim * 2;
          for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
              for (int k = 0; k < dim; ++k) {
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
              }
            }
          }
        }
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 4: {
        #define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * dim * dim)
        #define sigma_id (gid % VEC_LENGTH_AUTO)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + (sigma_id))
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))
        
        #define ham_real(i, j) ((i) * dim + (j))
        #define ham_imag(i, j) (dim * dim + (i) * dim + (j))

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
              real_t tmp_real = 0.0;
              real_t tmp_imag = 0.0;
              for (int k = 0; k < dim; ++k) {
                tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
              sigma_out[sigma_real(i, j)] += tmp_real;
              sigma_out[sigma_imag(i, j)] += tmp_imag;
            }
          }
        }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 5: {
        #define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
        #define sigma_id (gid % VEC_LENGTH_AUTO)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {

          for (int i = 0; i < DIM; ++i) {
            for (int j = 0; j < DIM; ++j) {
              real_t tmp_real = 0.0;
              real_t tmp_imag = 0.0;
              for (int k = 0; k < DIM; ++k) {
                tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
              sigma_out[sigma_real(i, j)] += tmp_real;
              sigma_out[sigma_imag(i, j)] += tmp_imag;
            }
          }
        }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 6: {
        #define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
        #define sigma_id (gid % VEC_LENGTH_AUTO)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
          for (int i = 0; i < DIM; ++i) {
            for (int k = 0; k < DIM; ++k) {
              real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
              real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
              real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
              real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
              for (int j = 0; j < DIM; ++j) {
                #ifdef USE_INITZERO
                real_t tmp_real = 0.0;
                real_t tmp_imag = 0.0;
                #else
                real_t tmp_real = sigma_out[sigma_real(i, j)];
                real_t tmp_imag = sigma_out[sigma_imag(i, j)];
                #endif
                tmp_imag -= ham_real_tmp * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_real_tmp * hamiltonian[ham_real(k, j)];
                tmp_imag += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
                tmp_real += ham_real_tmp * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
                tmp_real += ham_imag_tmp * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
                #ifdef USE_INITZERO
                sigma_out[sigma_real(i, j)] += tmp_real;
                sigma_out[sigma_imag(i, j)] += tmp_imag;
                #else
                sigma_out[sigma_real(i, j)] = tmp_real;
                sigma_out[sigma_imag(i, j)] = tmp_imag;
                #endif
              }
            }
          }
        }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 7: {
        #define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * dim * dim)
        #define sigma_id (gid % VEC_LENGTH_AUTO)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + (sigma_id))
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))
        #define ham_real(i, j) ((i) * dim + (j))
        #define ham_imag(i, j) (dim * dim + (i) * dim + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
          for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
              for (int k = 0; k < dim; ++k) {
                sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 8: {
        #define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
        #define sigma_id (gid % VEC_LENGTH_AUTO)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
          for (int i = 0; i < DIM; ++i) {
            for (int j = 0; j < DIM; ++j) {
              for (int k = 0; k < DIM; ++k) {
                sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 9: {
        #define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
        #define sigma_id (gid % VEC_LENGTH_AUTO)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;

        for (int gid = 0; gid < num; gid++) {
          // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
          for (int i = 0; i < DIM; ++i) {
            for (int k = 0; k < DIM; ++k) {
              real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
              real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
              real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
              real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
              for (int j = 0; j < DIM; ++j) {
                sigma_out[sigma_imag(i, j)] -= ham_real_tmp * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_real_tmp * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += ham_real_tmp * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += ham_imag_tmp * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 10: {
        #define package_id ((PACKAGES_PER_WG * g + p) * (VEC_LENGTH_AUTO * 2 * dim * dim))
        #define sigma_id (v)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + sigma_id)
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
        #define ham_real(i, j) ((i) * dim + (j))
        #define ham_imag(i, j) (dim * dim + (i) * dim + (j))

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
        
        for (int g = 0; g < (num + VEC_LENGTH_AUTO * PACKAGES_PER_WG - 1) / (VEC_LENGTH_AUTO * PACKAGES_PER_WG); g++)
          for (int p = 0; p < PACKAGES_PER_WG; p++) 
            for (int v = 0; v < VEC_LENGTH_AUTO; v++) {
              if ((g * PACKAGES_PER_WG + p) * VEC_LENGTH_AUTO + v >= num) continue;

              for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
                  real_t tmp_real = 0.0;
                  real_t tmp_imag = 0.0;
                  for (int k = 0; k < dim; ++k) {
                    tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                    tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                    tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                    tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                    tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                    tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                    tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                    tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
                  }
                  sigma_out[sigma_real(i, j)] += tmp_real;
                  sigma_out[sigma_imag(i, j)] += tmp_imag;
                }
              }
            }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 11: {
        #define package_id ((PACKAGES_PER_WG * g + p) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
        #define sigma_id (v)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
        
        for (int g = 0; g < (num + VEC_LENGTH_AUTO * PACKAGES_PER_WG - 1) / (VEC_LENGTH_AUTO * PACKAGES_PER_WG); g++)
          for (int p = 0; p < PACKAGES_PER_WG; p++) 
            for (int v = 0; v < VEC_LENGTH_AUTO; v++) {
              if ((g * PACKAGES_PER_WG + p) * VEC_LENGTH_AUTO + v >= num) continue;
              for (int i = 0; i < DIM; ++i) {
                for (int j = 0; j < DIM; ++j) {
                  real_t tmp_real = 0.0;
                  real_t tmp_imag = 0.0;
                  for (int k = 0; k < DIM; ++k) {
                    tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                    tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                    tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                    tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                    tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                    tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                    tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                    tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
                  }
                  sigma_out[sigma_real(i, j)] += tmp_real;
                  sigma_out[sigma_imag(i, j)] += tmp_imag;
                }
              }
            }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 12: {
        #define package_id ((PACKAGES_PER_WG * g + p) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
        #define sigma_id (v)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
        
        for (int g = 0; g < (num + VEC_LENGTH_AUTO * PACKAGES_PER_WG - 1) / (VEC_LENGTH_AUTO * PACKAGES_PER_WG); g++)
          for (int p = 0; p < PACKAGES_PER_WG; p++) 
            for (int v = 0; v < VEC_LENGTH_AUTO; v++) {
              if ((g * PACKAGES_PER_WG + p) * VEC_LENGTH_AUTO + v >= num) continue;
              for (int i = 0; i < DIM; ++i) {
                for (int k = 0; k < DIM; ++k) {
                  real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
                  real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
                  real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
                  real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
                  for (int j = 0; j < DIM; ++j) {
#ifdef USE_INITZERO
                    real_t tmp_real = 0.0;
                    real_t tmp_imag = 0.0;
#else
                    real_t tmp_real = sigma_out[sigma_real(i, j)];
                    real_t tmp_imag = sigma_out[sigma_imag(i, j)];
#endif
                    tmp_imag -= ham_real_tmp * sigma_in[sigma_real(k, j)];
                    tmp_imag += sigma_real_tmp * hamiltonian[ham_real(k, j)];
                    tmp_imag += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
                    tmp_imag -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
                    tmp_real += ham_real_tmp * sigma_in[sigma_imag(k, j)];
                    tmp_real -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
                    tmp_real += ham_imag_tmp * sigma_in[sigma_real(k, j)];
                    tmp_real -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
#ifdef USE_INITZERO
                    sigma_out[sigma_real(i, j)] += tmp_real;
                    sigma_out[sigma_imag(i, j)] += tmp_imag;
#else
                    sigma_out[sigma_real(i, j)] = tmp_real;
                    sigma_out[sigma_imag(i, j)] = tmp_imag;
#endif
                  }
                }
              }
            }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 13: {
        #define package_id ((PACKAGES_PER_WG * g + p) * (VEC_LENGTH_AUTO * 2 * dim * dim))
        #define sigma_id (v)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + sigma_id)
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
        #define ham_real(i, j) ((i) * dim + (j))
        #define ham_imag(i, j) (dim * dim + (i) * dim + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
        
        for (int g = 0; g < (num + VEC_LENGTH_AUTO * PACKAGES_PER_WG - 1) / (VEC_LENGTH_AUTO * PACKAGES_PER_WG); g++)
          for (int p = 0; p < PACKAGES_PER_WG; p++) 
            for (int v = 0; v < VEC_LENGTH_AUTO; v++) {
              if ((g * PACKAGES_PER_WG + p) * VEC_LENGTH_AUTO + v >= num) continue;
              for (int i = 0; i < dim; ++i) {
                for (int j = 0; j < dim; ++j) {
	          for (int k = 0; k < dim; ++k) {
                    sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                    sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                    sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                    sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                    sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                    sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                    sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                    sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
	          }
	        }
              }
            }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 14: {
        #define package_id ((PACKAGES_PER_WG * g + p) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
        #define sigma_id (v)
        
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
        
        for (int g = 0; g < (num + VEC_LENGTH_AUTO * PACKAGES_PER_WG - 1) / (VEC_LENGTH_AUTO * PACKAGES_PER_WG); g++)
          for (int p = 0; p < PACKAGES_PER_WG; p++) 
            for (int v = 0; v < VEC_LENGTH_AUTO; v++) {
              if ((g * PACKAGES_PER_WG + p) * VEC_LENGTH_AUTO + v >= num) continue;
              for (int i = 0; i < DIM; ++i) {
                for (int j = 0; j < DIM; ++j) {
	          for (int k = 0; k < DIM; ++k) {
                    sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                    sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                    sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                    sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                    sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                    sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                    sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                    sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
	          }
	        }
              }
            }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 15: {
        #define package_id ((PACKAGES_PER_WG * g + p) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
        #define sigma_id (v)
            
        #define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
        #define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
            
        for (int g = 0; g < (num + VEC_LENGTH_AUTO * PACKAGES_PER_WG - 1) / (VEC_LENGTH_AUTO * PACKAGES_PER_WG); g++)
          for (int p = 0; p < PACKAGES_PER_WG; p++) 
            for (int v = 0; v < VEC_LENGTH_AUTO; v++) {
              if ((g * PACKAGES_PER_WG + p) * VEC_LENGTH_AUTO + v >= num) continue;
              for (int i = 0; i < DIM; ++i) {
                for (int k = 0; k < DIM; ++k) {
                  real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
                  real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
                  real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
                  real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
	          for (int j = 0; j < DIM; ++j) {
                    sigma_out[sigma_imag(i, j)] -= ham_real_tmp * sigma_in[sigma_real(k, j)];
                    sigma_out[sigma_imag(i, j)] += sigma_real_tmp * hamiltonian[ham_real(k, j)];
                    sigma_out[sigma_imag(i, j)] += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
                    sigma_out[sigma_imag(i, j)] -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
                    sigma_out[sigma_real(i, j)] += ham_real_tmp * sigma_in[sigma_imag(k, j)];
                    sigma_out[sigma_real(i, j)] -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
                    sigma_out[sigma_real(i, j)] += ham_imag_tmp * sigma_in[sigma_real(k, j)];
                    sigma_out[sigma_real(i, j)] -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
	          }
	        }
              }
            }
#undef package_id
#undef sigma_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 16: {
        #define package_id (gid * dim * dim * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (dim * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (dim * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * dim + (j))
        #define ham_imag(i, j) (dim * dim + (i) * dim + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
              real_t tmp_real = real_t(0.0);
              real_t tmp_imag = real_t(0.0);
              for (int k = 0; k < dim; ++k) {
                tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
              sigma_out[sigma_real(i, j)] += tmp_real;
              sigma_out[sigma_imag(i, j)] += tmp_imag;
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 17: {
        #define package_id (gid * DIM * DIM * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (DIM * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (DIM * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < DIM; ++i) {
            for (int j = 0; j < DIM; ++j) {
              real_t tmp_real = real_t(0.0);
              real_t tmp_imag = real_t(0.0);
              for (int k = 0; k < DIM; ++k) {
                tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
              sigma_out[sigma_real(i, j)] += tmp_real;
              sigma_out[sigma_imag(i, j)] += tmp_imag;
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 18: {
        #define package_id (gid * DIM * DIM * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (DIM * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (DIM * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < DIM; ++i) {
            for (int k = 0; k < DIM; ++k) {
              const real_t ham_real_tmp = (hamiltonian[ham_real(i, k)]);
              const real_t ham_imag_tmp = (hamiltonian[ham_imag(i, k)]);
              const real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
              const real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
              for (int j = 0; j < DIM; ++j) {
                #ifdef USE_INITZERO
                real_t tmp_real = real_t(0.0);
                real_t tmp_imag = real_t(0.0);
                #else
                real_t tmp_real = sigma_out[sigma_real(i, j)];
                real_t tmp_imag = sigma_out[sigma_imag(i, j)];
                #endif
                tmp_imag -= ham_real_tmp * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_real_tmp * hamiltonian[ham_real(k, j)];
                tmp_imag += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
                tmp_real += ham_real_tmp * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
                tmp_real += ham_imag_tmp * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
                #ifdef USE_INITZERO
                sigma_out[sigma_real(i, j)] += tmp_real;
                sigma_out[sigma_imag(i, j)] += tmp_imag;
                #else
                sigma_out[sigma_real(i, j)] = tmp_real;
                sigma_out[sigma_imag(i, j)] = tmp_imag;
                #endif
              }
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 19: {
        #define package_id (gid * DIM * DIM * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (DIM * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (DIM * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
            
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < DIM; ++i) {
            for (int j = 0; j < DIM; ++j) {
              real_t tmp_real = real_t(0.0);
              real_t tmp_imag = real_t(0.0);
              for (int k = 0; k < DIM; ++k) {
                tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
              sigma_out[sigma_real(i, j)] += tmp_real;
              sigma_out[sigma_imag(i, j)] += tmp_imag;
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 20: {
        #define package_id (gid * dim * dim * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (dim * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (dim * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * dim + (j))
        #define ham_imag(i, j) (dim * dim + (i) * dim + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
              for (int k = 0; k < dim; ++k) {
                sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 21: {
        #define package_id (gid * DIM * DIM * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (DIM * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (DIM * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < DIM; ++i) {
            for (int j = 0; j < DIM; ++j) {
              for (int k = 0; k < DIM; ++k) {
                sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 22: {
        #define package_id (gid * DIM * DIM * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (DIM * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (DIM * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < DIM; ++i) {
            // prefetch result memory for the next inner loops 
            //prefetch(&sigma_out[sigma_real(i, j)], 2 * DIM);
            for (int j = 0; j < DIM; ++j) {
              for (int k = 0; k < DIM; ++k)
              {
                sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 23: {
        #define package_id (gid * DIM * DIM * 2)
        
        #define sigma_real(i, j) (((package_id + 2 * (DIM * (i) + (j)))) * VEC_LENGTH + lane)
        #define sigma_imag(i, j) (((package_id + 2 * (DIM * (i) + (j)) + 1)) * VEC_LENGTH + lane)
        
        #define ham_real(i, j) ((i) * DIM + (j))
        #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
    
        const real_t* __restrict sigma_in = (real_t*)sin;
              real_t* __restrict sigma_out = (real_t*)sout;
        const real_t* __restrict hamiltonian = (real_t*)ham;
          
        for (int gid = 0; gid < (num + VEC_LENGTH - 1) / VEC_LENGTH; gid++)
          for (int lane = 0; lane < VEC_LENGTH && gid * VEC_LENGTH + lane < num; ++lane) {
          for (int i = 0; i < DIM; ++i) {
            for (int k = 0; k < DIM; ++k) {
              real_t ham_real_tmp = (hamiltonian[ham_real(i, k)]);
              real_t ham_imag_tmp = (hamiltonian[ham_imag(i, k)]);
              real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
              real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
              for (int j = 0; j < DIM; ++j) {
                sigma_out[sigma_imag(i, j)] -= ham_real_tmp * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_imag(i, j)] += sigma_real_tmp * hamiltonian[ham_real(k, j)];
                sigma_out[sigma_imag(i, j)] += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_imag(i, j)] -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += ham_real_tmp * sigma_in[sigma_imag(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
                sigma_out[sigma_real(i, j)] += ham_imag_tmp * sigma_in[sigma_real(k, j)];
                sigma_out[sigma_real(i, j)] -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
              }
            }
          }
        }
#undef package_id
#undef sigma_real
#undef sigma_imag
#undef ham_real
#undef ham_imag
        break;
      }

      case 24:
        run_chunked_kernel(num, sin, sout, ham);
        break;
      default:
        throw std::invalid_argument("benchmark kernel unavailable");
  }
}

