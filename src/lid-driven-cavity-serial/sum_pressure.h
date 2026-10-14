// Explicit logical teams and lanes; each full tree level is a barrier phase.
for (int tid = 0; tid < (NUM*NUM/2)/BLOCK_SIZE; ++tid) {
  Real sum_cache[BLOCK_SIZE];
  for (int lid = 0; lid < BLOCK_SIZE; ++lid) {
    int gid = tid * BLOCK_SIZE + lid;
    int row = (gid % (NUM/2)) + 1; 
    int col = (gid / (NUM/2)) + 1; 

    int NUM_2 = NUM >> 1;

    Real pres_r = pres_red(col, row);
    Real pres_b = pres_black(col, row);

    // add squared pressure
    sum_cache[lid] = (pres_r * pres_r) + (pres_b * pres_b);

  }
  for (int stride = BLOCK_SIZE >> 1; stride != 0; stride >>= 1)
    for (int lid = 0; lid < stride; ++lid)
      sum_cache[lid] += sum_cache[lid + stride];
  pres_sum[tid] = sum_cache[0];
}
