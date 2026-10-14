#ifndef AXHELM_SERIAL_HPP
#define AXHELM_SERIAL_HPP

// Degree seven, with the same logical 8x8 lanes and eight k slices as the
// source kernels. Each plane phase completes before its neighbor reads.
// Component fields are independent; Ndim=3 retains its own reduction order.
inline void axhelmSerial(const int Ndim, const int Nelements, const int offset,
                         const float* ggeo, const float* D, const float* lambda,
                         const float* q, float* Aq) {
  for (int e = 0; e < Nelements; ++e) {
    for (int c = 0; c < Ndim; ++c) {
      float r_q[64][8], r_Aq[64][8];
      float s_q[64], s_Gqr[64], s_Gqs[64], r_Gqt[64], mass[64];

      for (int lane = 0; lane < 64; ++lane) {
        for (int k = 0; k < 8; ++k) {
          r_q[lane][k] = q[c*offset + e*512 + k*64 + lane];
          r_Aq[lane][k] = 0;
        }
      }

      for (int k = 0; k < 8; ++k) {
        // Plane load: all logical lanes become visible together.
        for (int lane = 0; lane < 64; ++lane) s_q[lane] = r_q[lane][k];

        // Derivatives and metric flux: no transpose reads until all lanes finish.
        for (int j = 0; j < 8; ++j) {
          for (int i = 0; i < 8; ++i) {
            const int lane = j*8+i;
            const int id = e*512 + k*64 + lane;
            const int gbase = e*7*512 + k*64 + lane;
            float qt = 0, qr = 0, qs = 0;
            for (int m = 0; m < 8; ++m) qt += D[k*8+m]*r_q[lane][m];
            for (int m = 0; m < 8; ++m) {
              qr += D[i*8+m]*s_q[j*8+m];
              qs += D[j*8+m]*s_q[m*8+i];
            }
            const float G00 = ggeo[gbase + 1*512];
            const float G01 = ggeo[gbase + 2*512];
            const float G02 = ggeo[gbase + 3*512];
            const float G11 = ggeo[gbase + 4*512];
            const float G12 = ggeo[gbase + 5*512];
            const float G22 = ggeo[gbase + 6*512];
            const float GwJ = ggeo[gbase];
            const float lam0 = lambda[id], lam1 = lambda[id+offset];
            s_Gqr[lane] = lam0*(G00*qr + G01*qs + G02*qt);
            s_Gqs[lane] = lam0*(G01*qr + G11*qs + G12*qt);
            r_Gqt[lane] = lam0*(G02*qr + G12*qs + G22*qt);
            mass[lane] = GwJ*lam1*r_q[lane][k];
          }
        }

        // Transpose contractions and k-scatter preserve each source path's
        // FP32 addition order, including mass placement and r/s interleaving.
        for (int j = 0; j < 8; ++j) {
          for (int i = 0; i < 8; ++i) {
            const int lane = j*8+i;
            if (Ndim == 1) {
              float Auk = mass[lane];
              for (int m = 0; m < 8; ++m) {
                Auk += D[m*8+j]*s_Gqs[m*8+i];
                r_Aq[lane][m] += D[k*8+m]*r_Gqt[lane];
                Auk += D[m*8+i]*s_Gqr[j*8+m];
              }
              r_Aq[lane][k] += Auk;
            } else {
              r_Aq[lane][k] += mass[lane];
              float tmp = 0;
              for (int m = 0; m < 8; ++m) {
                tmp += D[m*8+i]*s_Gqr[j*8+m];
                tmp += D[m*8+j]*s_Gqs[m*8+i];
                r_Aq[lane][m] += D[k*8+m]*r_Gqt[lane];
              }
              r_Aq[lane][k] += tmp;
            }
          }
        }
      }

      // Full output store, including the last element, lane and component.
      for (int lane = 0; lane < 64; ++lane)
        for (int k = 0; k < 8; ++k)
          Aq[c*offset + e*512 + k*64 + lane] = r_Aq[lane][k];
    }
  }
}
#endif
