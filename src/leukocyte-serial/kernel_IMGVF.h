// Plain-host lowering of the OMP/CUDA cell and 256-lane phases.
// Compute all lane values before committing the previous virtual block:
// this explicitly orders the source shared-memory buffering/barrier protocol.
for (int cell_num = 0; cell_num < num_cells; ++cell_num) {
  const int I_offset = host_I_offsets[cell_num];
  float *IMGVF_global = host_IMGVF_all + I_offset;
  const int m = host_m_array[cell_num], n = host_n_array[cell_num];
  if (m < 1 || n < 1 || m > 41 || n > 81) {
    fprintf(stderr, "MGVF cell dimensions exceed source 41x81 bounds\n");
    exit(EXIT_FAILURE);
  }
  float IMGVF[41*81], IMGVF_buffer[LOCAL_WORK_SIZE];
  float total_diff[LOCAL_WORK_SIZE], new_values[LOCAL_WORK_SIZE];
  float old_values[LOCAL_WORK_SIZE];
  int rows[LOCAL_WORK_SIZE], cols[LOCAL_WORK_SIZE];
  const int size = m*n;
  const int tb_count = (size + LOCAL_WORK_SIZE - 1) / LOCAL_WORK_SIZE;
  const FP_TYPE one_over_e = FP_CONST(1.0) / e_float;
  for (int p = 0; p < size; ++p) IMGVF[p] = IMGVF_global[p];
  int iterations = 0, cell_converged = 0;
  while (!cell_converged && iterations < max_iterations) {
    for (int tid = 0; tid < LOCAL_WORK_SIZE; ++tid) total_diff[tid] = 0.0f;
    for (int thread_block = 0; thread_block < tb_count; ++thread_block) {
      // Read/compute phase: no shared-image writes until every lane completes.
      for (int thread_id = 0; thread_id < LOCAL_WORK_SIZE; ++thread_id) {
        // Source reciprocal multiplication rounds down at exact row boundaries
        // for widths 41/47/55/61 (61 occurs in the authentic run). Integer
        // division restores the intended complete logical pixel grid.
        int i = (thread_id + thread_block * LOCAL_WORK_SIZE) / n;
        int j = (thread_id % n + thread_block * (LOCAL_WORK_SIZE % n)) % n;
        rows[thread_id] = i;
        cols[thread_id] = j;
        FP_TYPE new_val = FP_CONST(0.0), old_val = FP_CONST(0.0);
        if (i < m) {
				// Compute neighboring matrix element indices
				int rowU = (i == 0) ? 0 : i - 1;
				int rowD = (i == m - 1) ? m - 1 : i + 1;
				int colL = (j == 0) ? 0 : j - 1;
				int colR = (j == n - 1) ? n - 1 : j + 1;
				
				// Compute the difference between the matrix element and its eight neighbors
				old_val    = IMGVF[(i * n) + j];
				FP_TYPE U  = IMGVF[(rowU * n) + j   ] - old_val;
				FP_TYPE D  = IMGVF[(rowD * n) + j   ] - old_val;
				FP_TYPE L  = IMGVF[(i    * n) + colL] - old_val;
				FP_TYPE R  = IMGVF[(i    * n) + colR] - old_val;
				FP_TYPE UR = IMGVF[(rowU * n) + colR] - old_val;
				FP_TYPE DR = IMGVF[(rowD * n) + colR] - old_val;
				FP_TYPE UL = IMGVF[(rowU * n) + colL] - old_val;
				FP_TYPE DL = IMGVF[(rowD * n) + colL] - old_val;
				
				// Compute the regularized heaviside value for these differences
				FP_TYPE UHe  = heaviside((U  *       -vy_float)  * one_over_e);
				FP_TYPE DHe  = heaviside((D  *        vy_float)  * one_over_e);
				FP_TYPE LHe  = heaviside((L  *  -vx_float     )  * one_over_e);
				FP_TYPE RHe  = heaviside((R  *   vx_float     )  * one_over_e);
				FP_TYPE URHe = heaviside((UR * ( vx_float - vy_float)) * one_over_e);
				FP_TYPE DRHe = heaviside((DR * ( vx_float + vy_float)) * one_over_e);
				FP_TYPE ULHe = heaviside((UL * (-vx_float - vy_float)) * one_over_e);
				FP_TYPE DLHe = heaviside((DL * (-vx_float + vy_float)) * one_over_e);
				
				// Update the IMGVF value in two steps:
				// 1) Compute IMGVF += (mu / lambda)(UHe .*U  + DHe .*D  + LHe .*L  + RHe .*R +
				//                                   URHe.*UR + DRHe.*DR + ULHe.*UL + DLHe.*DL);
				new_val = old_val + (MU / LAMBDA) * (UHe  * U  + DHe  * D  + LHe  * L  + RHe  * R +
													 URHe * UR + DRHe * DR + ULHe * UL + DLHe * DL);
				// 2) Compute IMGVF -= (1 / lambda)(I .* (IMGVF - I))
				//FP_TYPE vI = I[(i * n) + j];
				FP_TYPE vI = host_I_all[I_offset+ (i * n) + j];
				new_val -= ((1.0 / LAMBDA) * vI * (new_val - vI));

        }
        new_values[thread_id] = new_val;
        old_values[thread_id] = old_val;
      }
      // Commit phase; the one-block delay keeps neighboring reads old.
      for (int thread_id = 0; thread_id < LOCAL_WORK_SIZE; ++thread_id) {
        if (thread_block > 0) {
          int p = (thread_block - 1) * LOCAL_WORK_SIZE + thread_id;
          if (p < size) IMGVF[p] = IMGVF_buffer[thread_id];
        }
        if (thread_block < tb_count - 1)
          IMGVF_buffer[thread_id] = new_values[thread_id];
        else if (rows[thread_id] < m)
          IMGVF[rows[thread_id]*n + cols[thread_id]] = new_values[thread_id];
        total_diff[thread_id] += fabsf(new_values[thread_id] - old_values[thread_id]);
      }
    }
    for (int tid = 0; tid < LOCAL_WORK_SIZE; ++tid) IMGVF_buffer[tid] = total_diff[tid];
    for (int th = NEXT_LOWEST_POWER_OF_TWO / 2; th > 0; th /= 2)
      for (int tid = 0; tid < th; ++tid)
        IMGVF_buffer[tid] += IMGVF_buffer[tid + th];
    FP_TYPE mean = IMGVF_buffer[0] / (FP_TYPE)size;
    if (mean < cutoff_float) cell_converged = 1;
    ++iterations;
  }
  for (int p = 0; p < size; ++p) IMGVF_global[p] = IMGVF[p];
}
