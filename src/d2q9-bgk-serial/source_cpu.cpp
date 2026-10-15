#include <math.h>
#include "lbm.h"
static inline bool isGreater(float x,float y){return x>y?1:0;}
// Test-only literal original CUDA cell math, no production calls.
void source_step(const t_param& p,float* const in[9],float* const out[9],const int* obstacles,float* partial,int* counts,int step,float* fields) {
  const float* Speed0A=in[0];
  float* Tmp0A=out[0];
  const float* Speed1A=in[1];
  float* Tmp1A=out[1];
  const float* Speed2A=in[2];
  float* Tmp2A=out[2];
  const float* Speed3A=in[3];
  float* Tmp3A=out[3];
  const float* Speed4A=in[4];
  float* Tmp4A=out[4];
  const float* Speed5A=in[5];
  float* Tmp5A=out[5];
  const float* Speed6A=in[6];
  float* Tmp6A=out[6];
  const float* Speed7A=in[7];
  float* Tmp7A=out[7];
  const float* Speed8A=in[8];
  float* Tmp8A=out[8];
  const int* ObstaclesA=obstacles;
  const int nx=p.nx,ny=p.ny;
  const float omega=p.omega,densityaccel=p.density*p.accel;
  const int teams=(p.nx/128)*p.ny;
  for(int tid=0;tid<teams;++tid) {
    float local_sum[128];
    int local_sum2[128];
    for(int lid=0;lid<128;++lid) {
      const int dim=128,gid=dim*tid+lid;
      /* get column and row indices */
      const int ii = (tid%(p.nx/128))*128+lid;
      const int jj = tid/(p.nx/128);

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
      const int y_n = (jj + 1) % ny;
      const int x_e = (ii + 1) % nx;
      const int y_s = (jj == 0) ? (jj + ny - 1) : (jj - 1);
      const int x_w = (ii == 0) ? (ii + nx - 1) : (ii - 1);

      /* propagate densities from neighbouring cells, following
       ** appropriate directions of travel and writing into
       ** scratch space grid */

      float tmp_s0 = Speed0A[ii + jj*nx];
      float tmp_s1 = (jj == ny-2 && (!ObstaclesA[x_w + jj*nx] && isGreater((Speed3A[x_w + jj*nx] - w11) , 0.f) && isGreater((Speed6A[x_w + jj*nx] - w21) , 0.f) && isGreater((Speed7A[x_w + jj*nx] - w21) , 0.f))) ? Speed1A[x_w + jj*nx]+w11 : Speed1A[x_w + jj*nx];
      float tmp_s2 = Speed2A[ii + y_s*nx];
      float tmp_s3 = (jj == ny-2 && (!ObstaclesA[x_e + jj*nx] && isGreater((Speed3A[x_e + jj*nx] - w11) , 0.f) && isGreater((Speed6A[x_e + jj*nx] - w21) , 0.f) && isGreater((Speed7A[x_e + jj*nx] - w21) , 0.f))) ? Speed3A[x_e + jj*nx]-w11 : Speed3A[x_e + jj*nx];
      float tmp_s4 = Speed4A[ii + y_n*nx];
      float tmp_s5 = (y_s == ny-2 && (!ObstaclesA[x_w + y_s*nx] && isGreater((Speed3A[x_w + y_s*nx] - w11) , 0.f) && isGreater((Speed6A[x_w + y_s*nx] - w21) , 0.f) && isGreater((Speed7A[x_w + y_s*nx] - w21) , 0.f))) ? Speed5A[x_w + y_s*nx]+w21 : Speed5A[x_w + y_s*nx];
      float tmp_s6 = (y_s == ny-2 && (!ObstaclesA[x_e + y_s*nx] && isGreater((Speed3A[x_e + y_s*nx] - w11) , 0.f) && isGreater((Speed6A[x_e + y_s*nx] - w21) , 0.f) && isGreater((Speed7A[x_e + y_s*nx] - w21) , 0.f))) ? Speed6A[x_e + y_s*nx]-w21 : Speed6A[x_e + y_s*nx];
      float tmp_s7 = (y_n == ny-2 && (!ObstaclesA[x_e + y_n*nx] && isGreater((Speed3A[x_e + y_n*nx] - w11) , 0.f) && isGreater((Speed6A[x_e + y_n*nx] - w21) , 0.f) && isGreater((Speed7A[x_e + y_n*nx] - w21) , 0.f))) ? Speed7A[x_e + y_n*nx]-w21 : Speed7A[x_e + y_n*nx];
      float tmp_s8 = (y_n == ny-2 && (!ObstaclesA[x_w + y_n*nx] && isGreater((Speed3A[x_w + y_n*nx] - w11) , 0.f) && isGreater((Speed6A[x_w + y_n*nx] - w21) , 0.f) && isGreater((Speed7A[x_w + y_n*nx] - w21) , 0.f))) ? Speed8A[x_w + y_n*nx]+w21 : Speed8A[x_w + y_n*nx];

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
      int expression = ObstaclesA[ii + jj*nx];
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
      local_density = 1.f/(tmp_s0 + tmp_s1 + tmp_s2 + tmp_s3 + tmp_s4 + tmp_s5 + tmp_s6 + tmp_s7 + tmp_s8);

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

      Tmp0A[ii + jj*nx] = tmp_s0;
      Tmp1A[ii + jj*nx] = tmp_s1;
      Tmp2A[ii + jj*nx] = tmp_s2;
      Tmp3A[ii + jj*nx] = tmp_s3;
      Tmp4A[ii + jj*nx] = tmp_s4;
      Tmp5A[ii + jj*nx] = tmp_s5;
      Tmp6A[ii + jj*nx] = tmp_s6;
      Tmp7A[ii + jj*nx] = tmp_s7;
      Tmp8A[ii + jj*nx] = tmp_s8;


      int local_idi = lid;
      int local_idj = 0;
      int local_sizei = 128;
      int local_sizej = 1;

      /* accumulate the norm of x- and y- velocity components */
      local_sum[local_idi + local_idj*local_sizei] = (ObstaclesA[ii + jj*nx]) ? 0 : hypotf(u_x,u_y);
      /* increase counter of inspected cells */
      local_sum2[local_idi + local_idj*local_sizei] = (ObstaclesA[ii + jj*nx]) ? 0 : 1 ;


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
