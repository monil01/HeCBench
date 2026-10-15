#include <math.h>
#include "lbm.h"
static inline bool isGreater(float x,float y){return x>y?1:0;}
// Literal original OMP cell math, all team/lane/barrier phases.
void lbm_step(const t_param& p,float* const in[9],float* const out[9],const int* obstacles,float* partial,int* counts,int step,float* fields) {
  const float* speeds0=in[0];
  float* tmp_speeds0=out[0];
  const float* speeds1=in[1];
  float* tmp_speeds1=out[1];
  const float* speeds2=in[2];
  float* tmp_speeds2=out[2];
  const float* speeds3=in[3];
  float* tmp_speeds3=out[3];
  const float* speeds4=in[4];
  float* tmp_speeds4=out[4];
  const float* speeds5=in[5];
  float* tmp_speeds5=out[5];
  const float* speeds6=in[6];
  float* tmp_speeds6=out[6];
  const float* speeds7=in[7];
  float* tmp_speeds7=out[7];
  const float* speeds8=in[8];
  float* tmp_speeds8=out[8];
  const unsigned int Nx=p.nx,Ny=p.ny;
  const float omega=p.omega,densityaccel=p.density*p.accel;
  const int teams=(p.nx/128)*p.ny;
  for(int tid=0;tid<teams;++tid) {
    float local_sum[128];
    float local_sum2[128];
    for(int lid=0;lid<128;++lid) {
      const int dim=128,gid=dim*tid+lid;
      /* get column and row indices */
      const int ii = gid % Nx;
      const int jj = gid / Nx;

      const float c_sq_inv = 3.f;
      const float c_sq = 1.f/c_sq_inv; /* square of speed of sound */
      const float temp1 = 4.5f;
      const float w1 = 1.f/9.f;
      const float w0 = 4.f * w1;  /* weighting factor */
      const float w2 = 1.f/36.f; /* weighting factor */
      const float w11 = densityaccel * w1;
      const float w21 = densityaccel * w2;

      /* determine indices of axis-direction neighbours
       ** respecting periodic boundary conditions (wrap around) */
      const int y_n = (jj + 1) % Ny;
      const int x_e = (ii + 1) % Nx;
      const int y_s = (jj == 0) ? (jj + Ny - 1) : (jj - 1);
      const int x_w = (ii == 0) ? (ii + Nx - 1) : (ii - 1);

      /* propagate densities from neighbouring cells, following
       ** appropriate directions of travel and writing into
       ** scratch space grid */

      float tmp_s0 = speeds0[ii + jj*Nx];
      float tmp_s1 = (jj == Ny-2 && (!obstacles[x_w + jj*Nx] && isGreater((speeds3[x_w + jj*Nx] - w11) , 0.f) && isGreater((speeds6[x_w + jj*Nx] - w21) , 0.f) && isGreater((speeds7[x_w + jj*Nx] - w21) , 0.f))) ? speeds1[x_w + jj*Nx]+w11 : speeds1[x_w + jj*Nx];
      float tmp_s2 = speeds2[ii + y_s*Nx];
      float tmp_s3 = (jj == Ny-2 && (!obstacles[x_e + jj*Nx] && isGreater((speeds3[x_e + jj*Nx] - w11) , 0.f) && isGreater((speeds6[x_e + jj*Nx] - w21) , 0.f) && isGreater((speeds7[x_e + jj*Nx] - w21) , 0.f))) ? speeds3[x_e + jj*Nx]-w11 : speeds3[x_e + jj*Nx];
      float tmp_s4 = speeds4[ii + y_n*Nx];
      float tmp_s5 = (y_s == Ny-2 && (!obstacles[x_w + y_s*Nx] && isGreater((speeds3[x_w + y_s*Nx] - w11) , 0.f) && isGreater((speeds6[x_w + y_s*Nx] - w21) , 0.f) && isGreater((speeds7[x_w + y_s*Nx] - w21) , 0.f))) ? speeds5[x_w + y_s*Nx]+w21 : speeds5[x_w + y_s*Nx];
      float tmp_s6 = (y_s == Ny-2 && (!obstacles[x_e + y_s*Nx] && isGreater((speeds3[x_e + y_s*Nx] - w11) , 0.f) && isGreater((speeds6[x_e + y_s*Nx] - w21) , 0.f) && isGreater((speeds7[x_e + y_s*Nx] - w21) , 0.f))) ? speeds6[x_e + y_s*Nx]-w21 : speeds6[x_e + y_s*Nx];
      float tmp_s7 = (y_n == Ny-2 && (!obstacles[x_e + y_n*Nx] && isGreater((speeds3[x_e + y_n*Nx] - w11) , 0.f) && isGreater((speeds6[x_e + y_n*Nx] - w21) , 0.f) && isGreater((speeds7[x_e + y_n*Nx] - w21) , 0.f))) ? speeds7[x_e + y_n*Nx]-w21 : speeds7[x_e + y_n*Nx];
      float tmp_s8 = (y_n == Ny-2 && (!obstacles[x_w + y_n*Nx] && isGreater((speeds3[x_w + y_n*Nx] - w11) , 0.f) && isGreater((speeds6[x_w + y_n*Nx] - w21) , 0.f) && isGreater((speeds7[x_w + y_n*Nx] - w21) , 0.f))) ? speeds8[x_w + y_n*Nx]+w21 : speeds8[x_w + y_n*Nx];

      /* compute local density total */
      float local_density = tmp_s0 + tmp_s1 + tmp_s2 + tmp_s3 + tmp_s4  + tmp_s5  + tmp_s6  + tmp_s7  + tmp_s8;
      const float local_density_recip = 1.f/(local_density);
      /* compute x velocity component */
      float u_x = (tmp_s1
          + tmp_s5
          + tmp_s8
          - tmp_s3
          - tmp_s6
          - tmp_s7)
        * local_density_recip;
      /* compute y velocity component */
      float u_y = (tmp_s2
          + tmp_s5
          + tmp_s6
          - tmp_s4
          - tmp_s8
          - tmp_s7)
        * local_density_recip;

      /* velocity squared */
      const float temp2 = - (u_x * u_x + u_y * u_y)/(2.f * c_sq);

      /* equilibrium densities */
      float d_equ[NSPEEDS];
      /* zero velocity density: weight w0 */
      d_equ[0] = w0 * local_density
        * (1.f + temp2);
      /* axis speeds: weight w1 */
      d_equ[1] = w1 * local_density * (1.f + u_x * c_sq_inv
          + (u_x * u_x) * temp1
          + temp2);
      d_equ[2] = w1 * local_density * (1.f + u_y * c_sq_inv
          + (u_y * u_y) * temp1
          + temp2);
      d_equ[3] = w1 * local_density * (1.f - u_x * c_sq_inv
          + (u_x * u_x) * temp1
          + temp2);
      d_equ[4] = w1 * local_density * (1.f - u_y * c_sq_inv
          + (u_y * u_y) * temp1
          + temp2);
      /* diagonal speeds: weight w2 */
      d_equ[5] = w2 * local_density * (1.f + (u_x + u_y) * c_sq_inv
          + ((u_x + u_y) * (u_x + u_y)) * temp1
          + temp2);
      d_equ[6] = w2 * local_density * (1.f + (-u_x + u_y) * c_sq_inv
          + ((-u_x + u_y) * (-u_x + u_y)) * temp1
          + temp2);
      d_equ[7] = w2 * local_density * (1.f + (-u_x - u_y) * c_sq_inv
          + ((-u_x - u_y) * (-u_x - u_y)) * temp1
          + temp2);
      d_equ[8] = w2 * local_density * (1.f + (u_x - u_y) * c_sq_inv
          + ((u_x - u_y) * (u_x - u_y)) * temp1
          + temp2);

      float tmp;
      int expression = obstacles[ii + jj*Nx];
      tmp_s0 = expression ? tmp_s0 : (tmp_s0 + omega * (d_equ[0] - tmp_s0));
      tmp = tmp_s1;
      tmp_s1 = expression ? tmp_s3 : (tmp_s1 + omega * (d_equ[1] - tmp_s1));
      tmp_s3 = expression ? tmp : (tmp_s3 + omega * (d_equ[3] - tmp_s3));
      tmp = tmp_s2;
      tmp_s2 = expression ? tmp_s4 : (tmp_s2 + omega * (d_equ[2] - tmp_s2));
      tmp_s4 = expression ? tmp : (tmp_s4 + omega * (d_equ[4] - tmp_s4));
      tmp = tmp_s5;
      tmp_s5 = expression ? tmp_s7 : (tmp_s5 + omega * (d_equ[5] - tmp_s5));
      tmp_s7 = expression ? tmp : (tmp_s7 + omega * (d_equ[7] - tmp_s7));
      tmp = tmp_s6;
      tmp_s6 = expression ? tmp_s8 : (tmp_s6 + omega * (d_equ[6] - tmp_s6));
      tmp_s8 = expression ? tmp : (tmp_s8 + omega * (d_equ[8] - tmp_s8));

      /* local density total */
      local_density = 1.f/((tmp_s0 + tmp_s1 + tmp_s2 + tmp_s3 + tmp_s4 + tmp_s5 + tmp_s6 + tmp_s7 + tmp_s8));

      /* x-component of velocity */
      u_x = (tmp_s1
          + tmp_s5
          + tmp_s8
          - tmp_s3
          - tmp_s6
          - tmp_s7)
        * local_density;
      /* compute y velocity component */
      u_y = (tmp_s2
          + tmp_s5
          + tmp_s6
          - tmp_s4
          - tmp_s7
          - tmp_s8)
        * local_density;

      tmp_speeds0[ii + jj*Nx] = tmp_s0;
      tmp_speeds1[ii + jj*Nx] = tmp_s1;
      tmp_speeds2[ii + jj*Nx] = tmp_s2;
      tmp_speeds3[ii + jj*Nx] = tmp_s3;
      tmp_speeds4[ii + jj*Nx] = tmp_s4;
      tmp_speeds5[ii + jj*Nx] = tmp_s5;
      tmp_speeds6[ii + jj*Nx] = tmp_s6;
      tmp_speeds7[ii + jj*Nx] = tmp_s7;
      tmp_speeds8[ii + jj*Nx] = tmp_s8;


      int local_idi = lid % LOCALSIZEX; 
      int local_idj = lid / LOCALSIZEX;
      int local_sizei = LOCALSIZEX;
      int local_sizej = LOCALSIZEY;
      /* accumulate the norm of x- and y- velocity components */
      local_sum[local_idi + local_idj*local_sizei] = (obstacles[ii + jj*Nx]) ? 0 : hypotf(u_x,u_y);
      /* increase counter of inspected cells */
      local_sum2[local_idi + local_idj*local_sizei] = (obstacles[ii + jj*Nx]) ? 0 : 1 ;


      if(fields) {
        fields[4*gid]=tmp_s0+tmp_s1+tmp_s2+tmp_s3+tmp_s4+tmp_s5+tmp_s6+tmp_s7+tmp_s8;
        fields[4*gid+1]=u_x;fields[4*gid+2]=u_y;
        fields[4*gid+3]=local_sum[lid];
      }
      (void)local_sizej;
    } // full source barrier before lane-zero ordered reduction
    float sum=0.0f;int count=0;
    for(int lane=0;lane<128;++lane){sum+=local_sum[lane];count+=local_sum2[lane];}
    partial[step*teams+tid]=sum;counts[step*teams+tid]=count;
  }
}
