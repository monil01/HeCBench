#pragma once
// Serial geometry/initialization from OMP main, scalar forces from CUDA md.
// FP32 expressions and per-particle home/neighbor/source-particle order retained.

static void initialize_boxes(int boxes1d, box_str *box_cpu) {
  int i, j, k, l, m, n, nh;
  // initialize number of home boxes
  nh = 0;

  // home boxes in z direction
  for(i=0; i<boxes1d; i++){
    // home boxes in y direction
    for(j=0; j<boxes1d; j++){
      // home boxes in x direction
      for(k=0; k<boxes1d; k++){

        // current home box
        box_cpu[nh].x = k;
        box_cpu[nh].y = j;
        box_cpu[nh].z = i;
        box_cpu[nh].number = nh;
        box_cpu[nh].offset = nh * NUMBER_PAR_PER_BOX;

        // initialize number of neighbor boxes
        box_cpu[nh].nn = 0;

        // neighbor boxes in z direction
        for(l=-1; l<2; l++){
          // neighbor boxes in y direction
          for(m=-1; m<2; m++){
            // neighbor boxes in x direction
            for(n=-1; n<2; n++){

              // check if (this neighbor exists) and (it is not the same as home box)
              if(    (((i+l)>=0 && (j+m)>=0 && (k+n)>=0)==true && ((i+l)<boxes1d && (j+m)<boxes1d && (k+n)<boxes1d)==true)  &&
                  (l==0 && m==0 && n==0)==false  ){

                // current neighbor box
                box_cpu[nh].nei[box_cpu[nh].nn].x = (k+n);
                box_cpu[nh].nei[box_cpu[nh].nn].y = (j+m);
                box_cpu[nh].nei[box_cpu[nh].nn].z = (i+l);
                box_cpu[nh].nei[box_cpu[nh].nn].number =  (box_cpu[nh].nei[box_cpu[nh].nn].z * boxes1d * boxes1d) + 
                  (box_cpu[nh].nei[box_cpu[nh].nn].y * boxes1d) + 
                  box_cpu[nh].nei[box_cpu[nh].nn].x;
                box_cpu[nh].nei[box_cpu[nh].nn].offset = box_cpu[nh].nei[box_cpu[nh].nn].number * NUMBER_PAR_PER_BOX;

                // increment neighbor box
                box_cpu[nh].nn = box_cpu[nh].nn + 1;

              }

            } // neighbor boxes in x direction
          } // neighbor boxes in y direction
        } // neighbor boxes in z direction

        // increment home box
        nh = nh + 1;

      } // home boxes in x direction
    } // home boxes in y direction
  } // home boxes in z direction


}

static void initialize_particles(long count, FOUR_VECTOR *rv_cpu, fp *qv_cpu,
                                  FOUR_VECTOR *fv_cpu) {
  long i;
  // random generator seed set to random value - time in this case
  srand(2);

  // input (distances)
  for(i=0; i<count; i=i+1){
    rv_cpu[i].v = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    // rv_cpu[i].v = 0.1;      // get a number in the range 0.1 - 1.0
    rv_cpu[i].x = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    // rv_cpu[i].x = 0.2;      // get a number in the range 0.1 - 1.0
    rv_cpu[i].y = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    // rv_cpu[i].y = 0.3;      // get a number in the range 0.1 - 1.0
    rv_cpu[i].z = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    // rv_cpu[i].z = 0.4;      // get a number in the range 0.1 - 1.0
  }

  // input (charge)
  for(i=0; i<count; i=i+1){
    qv_cpu[i] = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    // qv_cpu[i] = 0.5;      // get a number in the range 0.1 - 1.0
  }

  // output (forces)
  for(i=0; i<count; i=i+1){
    fv_cpu[i].v = 0;                // set to 0, because kernels keeps adding to initial value
    fv_cpu[i].x = 0;                // set to 0, because kernels keeps adding to initial value
    fv_cpu[i].y = 0;                // set to 0, because kernels keeps adding to initial value
    fv_cpu[i].z = 0;                // set to 0, because kernels keeps adding to initial value
  }


}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void compute_forces(long number_boxes, const box_str *box_cpu,
                           const FOUR_VECTOR *rv_cpu, const fp *qv_cpu,
                           FOUR_VECTOR *fv_cpu, fp alpha) {
  fp a2 = 2*alpha*alpha;
  for (long bx = 0; bx < number_boxes; ++bx) {
    long first_i = box_cpu[bx].offset;
    for (int k = 0; k < 1 + box_cpu[bx].nn; ++k) {
      int pointer = k == 0 ? (int)bx : box_cpu[bx].nei[k-1].number;
      long first_j = box_cpu[pointer].offset;
      for (int i = 0; i < NUMBER_PAR_PER_BOX; ++i) {
        const FOUR_VECTOR &A = rv_cpu[first_i+i];
        for (int j = 0; j < NUMBER_PAR_PER_BOX; ++j) {
          const FOUR_VECTOR &B = rv_cpu[first_j+j];
          fp r2 = A.v + B.v - DOT(A,B);
          fp u2 = a2*r2;
          fp vij = exp(-u2);
          fp fs = 2*vij;
          THREE_VECTOR d;
          d.x = A.x - B.x;
          fp fxij = fs*d.x;
          d.y = A.y - B.y;
          fp fyij = fs*d.y;
          d.z = A.z - B.z;
          fp fzij = fs*d.z;
          fv_cpu[first_i+i].v += qv_cpu[first_j+j]*vij;
          fv_cpu[first_i+i].x += qv_cpu[first_j+j]*fxij;
          fv_cpu[first_i+i].y += qv_cpu[first_j+j]*fyij;
          fv_cpu[first_i+i].z += qv_cpu[first_j+j]*fzij;
        }
      }
    }
  }
}

