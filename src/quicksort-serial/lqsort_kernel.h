// Source local partition/explicit stack/bitonic-tail pipeline. Every logical
// lane finishes each source barrier-separated phase before ANY next phase.
for (uint blockid = 0; blockid < done_size; ++blockid) {
  workstack_record workstack[QUICKSORT_BLOCK_SIZE/SORT_THRESHOLD];
  int workstack_pointer = 0;
  T mys[QUICKSORT_BLOCK_SIZE], mysn[QUICKSORT_BLOCK_SIZE], temp[SORT_THRESHOLD];
  uint lt[LQSORT_LOCAL_WORKGROUP_SIZE+1], gt[LQSORT_LOCAL_WORKGROUP_SIZE+1];
  work_record<T> block = seqs[blockid];
  uint d_offset = block.start, end = block.end - d_offset;
  uint direction = 1;
  workstack[0] = workstack_record{0, end, direction};
  for (uint localid = 0; localid < LQSORT_LOCAL_WORKGROUP_SIZE; ++localid)
    for (uint i = localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE)
      mys[i] = block.direction == 1 ? d[i+d_offset] : dn[i+d_offset];
  while (workstack_pointer >= 0) {
    workstack_record wr = workstack[workstack_pointer--];
    uint start = wr.start;
    end = wr.end;
    direction = wr.direction;
    T *s = direction == 1 ? mys : mysn;
    T *sn = direction == 1 ? mysn : mys;
    uint pivot = s[start];
    if (start < end) pivot = median(pivot, s[(start+end) >> 1], s[end-1]);
    for (uint localid = 0; localid < LQSORT_LOCAL_WORKGROUP_SIZE; ++localid) {
      uint ltp = 0, gtp = 0;
      for (uint i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
        uint tmp = s[i];
        if (tmp < pivot) ++ltp;
        if (tmp > pivot) ++gtp;
      }
      lt[localid] = ltp; gt[localid] = gtp;
    }
    uint ltsum, gtsum;
    partition_scan(lt, gt, LQSORT_LOCAL_WORKGROUP_SIZE, ltsum, gtsum);
    for (uint localid = 0; localid < LQSORT_LOCAL_WORKGROUP_SIZE; ++localid) {
      uint lfrom = start + lt[localid], gfrom = end - gt[localid+1];
      for (uint i = start + localid; i < end; i += LQSORT_LOCAL_WORKGROUP_SIZE) {
        uint tmp = s[i];
        if (tmp < pivot) sn[lfrom++] = tmp;
        if (tmp > pivot) sn[gfrom++] = tmp;
      }
    }
    for (uint localid = 0; localid < LQSORT_LOCAL_WORKGROUP_SIZE; ++localid)
      for (uint i = start+ltsum+localid; i < end-gtsum; i += LQSORT_LOCAL_WORKGROUP_SIZE)
        d[i+d_offset] = pivot;
    if (ltsum <= SORT_THRESHOLD)
      sort_threshold(sn, d+d_offset, start, start+ltsum, temp);
    else { PUSH(start, start+ltsum); }
    if (gtsum <= SORT_THRESHOLD)
      sort_threshold(sn, d+d_offset, end-gtsum, end, temp);
    else { PUSH(end-gtsum, end); }
  }
}


