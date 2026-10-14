#pragma once
// Read-only CUDA kernel.h semantics translated to host phases. All 100
// staging entries are loaded before the phase that consumes them; virtual
// thread lanes enumerate the original tx/NUMBER_THREADS particle mapping.
// This is a separate source reference, not a call to compute_forces and not
// a claim of GPU execution or device math parity.
static void source_phase_reference(long number_boxes, const box_str *boxes,
                                    const FOUR_VECTOR *rv, const fp *q,
                                    FOUR_VECTOR *force, fp alpha) {
  for (long bx = 0; bx < number_boxes; ++bx) {
    FOUR_VECTOR rA_shared[100], rB_shared[100];
    fp qB_shared[100];
    fp a2 = 2*alpha*alpha;
    int first_i = boxes[bx].offset;
    for (int tx = 0; tx < NUMBER_THREADS; ++tx)
      for (int wtx = tx; wtx < NUMBER_PAR_PER_BOX; wtx += NUMBER_THREADS)
        rA_shared[wtx] = rv[first_i+wtx];
    for (int k = 0; k < 1 + boxes[bx].nn; ++k) {
      int pointer = k == 0 ? (int)bx : boxes[bx].nei[k-1].number;
      int first_j = boxes[pointer].offset;
      for (int tx = 0; tx < NUMBER_THREADS; ++tx)
        for (int wtx = tx; wtx < NUMBER_PAR_PER_BOX; wtx += NUMBER_THREADS) {
          rB_shared[wtx] = rv[first_j+wtx];
          qB_shared[wtx] = q[first_j+wtx];
        }
      for (int tx = 0; tx < NUMBER_THREADS; ++tx)
        for (int wtx = tx; wtx < NUMBER_PAR_PER_BOX; wtx += NUMBER_THREADS)
          for (int j = 0; j < NUMBER_PAR_PER_BOX; ++j) {
            fp r2 = rA_shared[wtx].v + rB_shared[j].v - DOT(rA_shared[wtx],rB_shared[j]);
            fp u2 = a2*r2;
            fp vij = exp(-u2);
            fp fs = 2*vij;
            THREE_VECTOR d;
            d.x = rA_shared[wtx].x - rB_shared[j].x;
            fp fxij = fs*d.x;
            d.y = rA_shared[wtx].y - rB_shared[j].y;
            fp fyij = fs*d.y;
            d.z = rA_shared[wtx].z - rB_shared[j].z;
            fp fzij = fs*d.z;
            force[first_i+wtx].v += qB_shared[j]*vij;
            force[first_i+wtx].x += qB_shared[j]*fxij;
            force[first_i+wtx].y += qB_shared[j]*fyij;
            force[first_i+wtx].z += qB_shared[j]*fzij;
          }
    }
  }
}
