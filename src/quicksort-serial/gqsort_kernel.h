// Source global partition kernel: one complete scalar team per block.
for (int blockid = 0; blockid < blocks_size; ++blockid) {
  uint lt[GQSORT_LOCAL_WORKGROUP_SIZE+1], gt[GQSORT_LOCAL_WORKGROUP_SIZE+1];
  block_record<T> block = blocksb[blockid];
  uint start = block.start, end = block.end, pivot = block.pivot;
  uint direction = block.direction;
  parent_record *pparent = parentsb + block.parent;
  T *s = direction == 1 ? d : dn;
  T *sn = direction == 1 ? dn : d;
  // Count ALL lanes before scan; preserve source strided traversal.
  for (uint localid = 0; localid < GQSORT_LOCAL_WORKGROUP_SIZE; ++localid) {
    uint ltp = 0, gtp = 0;
    for (uint i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
      T tmp = s[i];
      if (tmp < pivot) ++ltp;
      if (tmp > pivot) ++gtp;
    }
    lt[localid] = ltp; gt[localid] = gtp;
  }
  uint ltsum, gtsum;
  partition_scan(lt, gt, GQSORT_LOCAL_WORKGROUP_SIZE, ltsum, gtsum);
  // Source lane0 atomics serialized in ascending block order.
  uint lbeg = pparent->sstart;
  pparent->sstart += ltsum;
  uint gbeg = pparent->send;
  pparent->send -= gtsum;
  gbeg -= gtsum;
  for (uint localid = 0; localid < GQSORT_LOCAL_WORKGROUP_SIZE; ++localid) {
    uint lfrom = lbeg + lt[localid], gfrom = gbeg + gt[localid];
    for (uint i = start + localid; i < end; i += GQSORT_LOCAL_WORKGROUP_SIZE) {
      T tmp = s[i];
      if (tmp < pivot) sn[lfrom++] = tmp;
      if (tmp > pivot) sn[gfrom++] = tmp;
    }
  }
  uint old_blockcount = pparent->blockcount--;
  if (old_blockcount == 0) {
    uint sstart = pparent->sstart, send = pparent->send;
    uint oldstart = pparent->oldstart, oldend = pparent->oldend;
    for (uint i = sstart; i < send; ++i) d[i] = pivot;
    // Empty child is discarded. Avoid original unwritten scratch read used
    // solely to populate its unused pivot; all nonempty pivot math unchanged.
    T lpivot = pivot, gpivot = pivot;
    if (oldstart < sstart)
      lpivot = median(sn[oldstart], sn[(oldstart+sstart) >> 1], sn[sstart-1]);
    if (send < oldend)
      gpivot = median(sn[send], sn[(oldend+send) >> 1], sn[oldend-1]);
    direction ^= 1;
    result[2*blockid] = work_record<T>(oldstart, sstart, lpivot, direction);
    result[2*blockid+1] = work_record<T>(send, oldend, gpivot, direction);
  }
}
