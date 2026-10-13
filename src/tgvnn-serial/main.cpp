/*
  This file is part of the TGV package (https://github.com/chixindebaoyu/tgvnn).

  The MIT License (MIT)

  Copyright (c) Dong Wang

  Permission is hereby granted, free of charge, to any person obtaining a # copy
  of this software and associated documentation files (the "Software"), to # deal
  in the Software without restriction, including without limitation the # rights
  to use, copy, modify, merge, publish, distribute, sublicense, and/or # sell
  copies of the Software, and to permit persons to whom the Software is
  furnished to do so, subject to the following conditions:

  The above copyright notice and this permission notice shall be included # in all
  copies or substantial portions of the Software.

  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS # OR
  IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
  FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL # THE
  AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
  LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING # FROM,
  OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS # IN THE
  SOFTWARE.
*/

#include <stdbool.h>
#include <stdlib.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <err.h>
#include <errno.h>
#include <getopt.h>
#include <string.h>
#include <math.h>
#include <complex.h>
#include <stdint.h>
#include <chrono>


#include "float2math.h"
#include "ra.h"
#include <vector>
#include <complex>
#include <algorithm>
float serial_norm(const float *a, size_t n) {
  double sum=0; for(size_t i=0;i<n;++i) sum+=double(a[i])*a[i];
  return float(sqrt(sum));
}

//Configuration parameters
int blocksize = 128;
int gridsize = 128;

void *
mallocAssert(const size_t n, const char *file, int line)
{
    void *p = malloc(n);
    if (p == NULL)
    {
        printf("Malloc failed from %s:%d", file, line);
        abort();
    }
    return p;
}
#define safe_malloc(n) mallocAssert(n, __FILE__, __LINE__);

void
freeAssert(void *p, const char *file, int line)
{
    if (p == NULL)
    {
        printf("Free failed from %s:%d", file, line);
        abort();
    }
}
#define safe_free(x) freeAssert(x, __FILE__, __LINE__);

void
print_usage()
{
    fprintf(stderr, "Dynamic MRI reconstruction using Primal-Dual algorithm\n");
    fprintf(stderr, "Decomposition of second order TGV and nuclear norm\n");
    fprintf(stderr, "Usage: runtgv [OPTION] <img.ra> <mask.ra>\n");
    fprintf(stderr, "\t-o, --output <output.ra>\t recon output RA file\n");
    fprintf(stderr, "\t-i, --iter n\t\t\t iteration number\n");
    fprintf(stderr, "\t-a, --alpha n\t\t\t parameter for TGV\n");
    fprintf(stderr, "\t-b, --beta n\t\t\t parameter for nuclear norm\n");
    fprintf(stderr, "\t-s, --sigma n\t\t\t dual stepsize\n");
    fprintf(stderr, "\t-t, --tau n\t\t\t primal stepsize\n");
    fprintf(stderr, "\t-m, --mu n\t\t\t temporal stepsize\n");
    fprintf(stderr, "\t-G, --gridsize n\t\t set GPU gridsize\n");
    fprintf(stderr, "\t-B, --blocksize n\t\t set GPU blocksize\n");
    fprintf(stderr, "\t-h\t\t\t\t show this help\n");
}

void
save_rafile(float2 *h_out, const char *out_path,
  const size_t dim0, const size_t dim1, const size_t dim2, const size_t dim3)
{
    // save out
    ra_t out;
    out.flags = 0;
    out.eltype = RA_TYPE_COMPLEX;
    out.elbyte = sizeof(float2);
    out.size = dim0 * dim1 * dim2 * dim3 * sizeof(float2);
    out.ndims = 4;
    out.dims = (uint64_t *) safe_malloc(out.ndims * sizeof(uint64_t));
    out.dims[0] = dim0;
    out.dims[1] = dim1;
    out.dims[2] = dim2;
    out.dims[3] = dim3;
    out.data = (uint8_t *) h_out;
    ra_write(&out, out_path);
    ra_free(&out);
}

void
scaledata (float2 *d_array, const size_t array_size, const float factor)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    d_array[id] *= factor;
  }
}

float
compute_alpha (float alpha0, float alpha1, int iter, int index)
{
  return expf(float(index)/float(iter)*logf(alpha1) +
          (float(iter)-float(index))/float(iter)*logf(alpha0));
}

float compute_maxmag(float2 *a, size_t n) {
  // BLAS icamax selects the first maximum of |real|+|imag|,
  // then the original benchmark scales by that element's |real|.
  size_t k=0;
  for(size_t i=1;i<n;++i)
    if(fabsf(a[i].x)+fabsf(a[i].y)>fabsf(a[k].x)+fabsf(a[k].y)) k=i;
  return fabsf(a[k].x);
}

void
arrayadd (float2 *array_c, const float2 *array_a, const float2 *array_b,
          const size_t array_size, float alpha, float beta)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    array_c[id] = alpha*array_a[id] + beta*array_b[id];
  }
}

void
arrayadd (float *array_c, const float *array_a, const float *array_b,
          const size_t array_size, float alpha, float beta)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    array_c[id] = alpha*array_a[id] + beta*array_b[id];
  }
}

void
arraydot (float2 *array_c, const float2 *array_a, const float2 *array_b,
          const size_t array_size, float alpha = 1.f)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    array_c[id] = alpha*array_a[id]*array_b[id];
  }
}

void
arrayreal (float2 *d_out, const float2 *d_in, size_t array_size)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    d_out[id] = make_float2(fmaxf(d_in[id].x, 0.f));
  }
}

#include "spectral.h"
void
update_r (float2 *d_r, float2 *d_tmp,
          const float2 *d_imgb, const size_t N, const float sigma)
{
  for (size_t id = 0; id < N; ++id)
  {
    d_tmp[id] = d_tmp[id] - d_imgb[id];
    d_r[id] = (d_r[id] + sigma*d_tmp[id])/(1.f+sigma);
  }
}

void
update_r (float2 *d_r, float2 *d_lbar, float2 *d_sbar,
  float2 *d_imgb, float2 *d_tmp, float2 *d_mask, const float sigma,
  const size_t N, const size_t rows, const size_t cols)
{
  arrayadd(d_tmp, d_lbar, d_sbar, N, 1.f, 1.f);
  forward(d_tmp, d_tmp, d_mask, N, rows, cols);
  update_r(d_r, d_tmp, d_imgb, N, sigma);
}

void
grad_xx (float2 *d_out, const float2 *d_in, const size_t N,
  const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < N - rows*ndyn; ++id)
  {
    // (the index inside a group) + (the index of the group) * offset
    size_t idx = id%(rows*(cols-1)) + id/(rows*(cols-1))*(rows*cols);

    d_out[idx] = d_in[idx+rows] - d_in[idx];
  }
}

void
grad_xx_bound(float2 *d_array, const size_t N,
  const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < rows*ndyn; ++id)
    {
      size_t idx = id%rows + id/rows*(rows*cols) + rows*(cols-1);

      d_array[idx] = make_float2(0.f);
    }
}

void
grad_yy (float2 *d_out, const float2 *d_in, const size_t N,
         const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < N - cols*ndyn; ++id)
  {
    size_t idx = id%(rows-1) + id/(rows-1)*rows;

    d_out[idx] = d_in[idx+1] - d_in[idx];
  }
}

void
grad_yy_bound(float2 *d_array, const size_t N,
              const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < cols*ndyn; ++id)
  {
    size_t idx = id*rows + (rows-1);

    d_array[idx] = make_float2(0.f);
  }
}

void
grad_tt (float2 *d_out, const float2 *d_in, const size_t N,
         const size_t rows, const size_t cols, const size_t ndyn,
         float mu)
{
  for (size_t id = 0; id < N - rows*cols; ++id)
  {
    d_out[id] = (d_in[id+rows*cols] - d_in[id])/mu;
  }
}

void
grad_tt_bound(float2 *d_array, const size_t N,
              const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < rows*cols; ++id)
  {
    d_array[id + (ndyn-1)*rows*cols] = make_float2(0.f);
  }
}

void
grad (float2 *d_out, float2 *d_in, const size_t N,
    const size_t rows, const size_t cols, const size_t ndyn,
    float mu, char mode)
{
  switch (mode)
  {
    case 'x':
      grad_xx(d_out, d_in, N, rows, cols, ndyn);
      grad_xx_bound(d_out, N, rows, cols, ndyn);
      break;
    case 'y':
      grad_yy(d_out, d_in, N, rows, cols, ndyn);
      grad_yy_bound(d_out, N, rows, cols, ndyn);
      break;
    case 't':
      grad_tt(d_out, d_in, N, rows, cols, ndyn, mu);
      grad_tt_bound(d_out, N, rows, cols, ndyn);
      break;
    default:
      printf("Please select x, y or z!\n");
      break;
  }
}

void
proj_p (float2 *d_p, const float2 *d_tmp, const float2 *d_wbar,
        const size_t N, float sigma, float alpha)
{
  float absp, denom;
  for (size_t id = 0; id < N; ++id)
  {
    d_p[id] = d_p[id] - sigma*(d_tmp[id] + d_wbar[id]);
    d_p[id+N] = d_p[id+N] - sigma*(d_tmp[id+N] + d_wbar[id+N]);
    d_p[id+2*N] = d_p[id+2*N] - sigma*(d_tmp[id+2*N] + d_wbar[id+2*N]);

    absp = sqrtf(abs(d_p[id])*abs(d_p[id]) + abs(d_p[id+N])*abs(d_p[id+N])
      + abs(d_p[id+2*N])*abs(d_p[id+2*N]));
    denom = fmaxf(1.f, absp/alpha);

    d_p[id] = d_p[id]/denom;
    d_p[id+N] = d_p[id+N]/denom;
    d_p[id+2*N] = d_p[id+2*N]/denom;
  }
}

void
grad_xx_adj (float2 *d_out, const float2 *d_in, const size_t N,
             const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < N - 2*rows*ndyn; ++id)
    {
      size_t idx = id%(rows*(cols-2)) + id/(rows*(cols-2))*(rows*cols) + rows;

      d_out[idx] = d_in[idx] - d_in[idx-rows];
    }
}

void
grad_xx_adj_zero (float2 *d_out, const float2 *d_in,
                  const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < rows*ndyn; ++id)
  {
    size_t idx = id%rows + id/rows*(rows*cols);

    d_out[idx] = d_in[idx];
  }
}

void
grad_xx_adj_bound (float2 *d_out, const float2 *d_in,
  const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < rows*ndyn; ++id)
  {
    size_t idx = id%rows + id/rows*(rows*cols) + rows*(cols-1);

    d_out[idx] = -1.f*(d_in[idx-rows]);
  }
}

void
grad_yy_adj (float2 *d_out, const float2 *d_in, const size_t N,
             const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < N - 2*cols*ndyn; ++id)
  {
    size_t idx = id%(rows-2) + id/(rows-2)*rows + 1;

    d_out[idx] = d_in[idx] - d_in[idx-1];
  }
}

void
grad_yy_adj_zero (float2 *d_out, const float2 *d_in,
                  const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < cols*ndyn; ++id)
  {
    size_t idx = id*rows;

    d_out[idx] = d_in[idx];
  }
}

void
grad_yy_adj_bound (float2 *d_out, const float2 *d_in,
                   const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < cols*ndyn; ++id)
  {
    size_t idx = id*rows + (rows-1);

    d_out[idx] = -1.f*d_in[idx-1];
  }
}

void
grad_tt_adj (float2 *d_out, const float2 *d_in, const size_t N,
             const size_t rows, const size_t cols, const size_t ndyn,
             float mu)
{
  size_t stride = rows*cols;
  for (size_t id = 0; id < N - 2*rows*cols; ++id)
  {
    d_out[id+stride] = (d_in[id+stride] - d_in[id])/mu;
  }
}

void
grad_tt_adj_zero (float2 *d_out, const float2 *d_in,
                  const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < rows*cols; ++id)
  {
    size_t idx = id;
    d_out[idx] = d_in[idx];
  }
}

void
grad_tt_adj_bound (float2 *d_out, float2 *d_in,
                   const size_t rows, const size_t cols, const size_t ndyn)
{
  for (size_t id = 0; id < rows*cols; ++id)
  {
    size_t idx = id + rows*cols*(ndyn-1);
    d_out[idx] = -1.f*d_in[idx-rows*cols];
  }
}

void
grad_adj (float2 *d_out, float2 *d_in, const size_t N,
  const size_t rows, const size_t cols, const size_t ndyn,
  float mu, char mode)
{
  switch (mode)
  {
    case 'x':
      grad_xx_adj(d_out, d_in, N, rows, cols, ndyn);
      grad_xx_adj_zero(d_out, d_in, rows, cols, ndyn);
      grad_xx_adj_bound(d_out, d_in, rows, cols, ndyn);
      break;
    case 'y':
      grad_yy_adj(d_out, d_in, N, rows, cols, ndyn);
      grad_yy_adj_zero(d_out, d_in, rows, cols, ndyn);
      grad_yy_adj_bound(d_out, d_in, rows, cols, ndyn);
      break;
    case 't':
      grad_tt_adj(d_out, d_in, N, rows, cols, ndyn, mu);
      grad_tt_adj_zero(d_out, d_in, rows, cols, ndyn);
      grad_tt_adj_bound(d_out, d_in, rows, cols, ndyn);
      break;
    default:
      printf("Please select x, y or z!\n");
      break;
  }
}

void
proj_q (float2 *d_q, float2 *d_tmp,
        const size_t N, const float sigma, const float alpha)
{
  float absq, denom;
  for (size_t id = 0; id < N; ++id)
    {
      d_tmp[id] = d_tmp[id+3*N];
      d_tmp[id+N] = d_tmp[id+4*N];
      d_tmp[id+2*N] = d_tmp[id+5*N];
      d_tmp[id+3*N] = (d_tmp[id+6*N] + d_tmp[id+7*N])/2.f;
      d_tmp[id+4*N] = (d_tmp[id+8*N] + d_tmp[id+9*N])/2.f;
      d_tmp[id+5*N] = (d_tmp[id+10*N] + d_tmp[id+11*N])/2.f;

      d_q[id] = d_q[id] - sigma*d_tmp[id];
      d_q[id+N] = d_q[id+N] - sigma*d_tmp[id+N];
      d_q[id+2*N] = d_q[id+2*N] - sigma*d_tmp[id+2*N];
      d_q[id+3*N] = d_q[id+3*N] - sigma*d_tmp[id+3*N];
      d_q[id+4*N] = d_q[id+4*N] - sigma*d_tmp[id+4*N];
      d_q[id+5*N] = d_q[id+5*N] - sigma*d_tmp[id+5*N];

      absq = sqrtf(abs(d_q[id])*abs(d_q[id])
                 + abs(d_q[id+N])*abs(d_q[id+N])
                 + abs(d_q[id+2*N])*abs(d_q[id+2*N])
                 + 2*abs(d_q[id+3*N])*abs(d_q[id+3*N])
                 + 2*abs(d_q[id+4*N])*abs(d_q[id+4*N])
                 + 2*abs(d_q[id+5*N])*abs(d_q[id+5*N]));
      denom = fmaxf(1.f, absq/alpha);

      d_q[id] = d_q[id]/denom;
      d_q[id+N] = d_q[id+N]/denom;
      d_q[id+2*N] = d_q[id+2*N]/denom;
      d_q[id+3*N] = d_q[id+3*N]/denom;
      d_q[id+4*N] = d_q[id+4*N]/denom;
      d_q[id+5*N] = d_q[id+5*N]/denom;
    }
}

void
update_s (float2 *d_imgs, const float2 *d_tmp, const float2 *d_imgz,
          const size_t N, const float tau)
{
  float2 divp;
  for (size_t id = 0; id < N; ++id)
  {
    divp = d_tmp[id] + d_tmp[id+N] + d_tmp[id+2*N];
    d_imgs[id] = d_imgs[id] - tau*(d_imgz[id] + divp);
  }
}

void
update_w (float2 *d_w, const float2 *d_tmp, const float2 *d_p,
          const size_t N, const float tau)
{
  float2 divq;
  for (size_t id = 0; id < N; ++id)
  {
    divq = d_tmp[id+3*N] + d_tmp[id+4*N] + d_tmp[id+5*N];
    d_w[id] = d_w[id] - tau*(divq - d_p[id]);

    divq = d_tmp[id+6*N] + d_tmp[id+7*N] + d_tmp[id+8*N];
    d_w[id+N] = d_w[id+N] - tau*(divq - d_p[id+N]);

    divq = d_tmp[id+9*N] + d_tmp[id+10*N] + d_tmp[id+11*N];
    d_w[id+2*N] = d_w[id+2*N] - tau*(divq - d_p[id+2*N]);
  }
}

void
shrink(float2 *d_array2, float *d_array,
       const float beta, const int array_size)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    d_array[id] = fmaxf(d_array[id] - beta, 0.f);
    d_array2[id] = make_float2(d_array[id]);
  }
}

void
arrayabs(float *d_array, const float2 *d_array2, const size_t array_size)
{
  for (size_t id = 0; id < array_size; ++id)
  {
    d_array[id] = abs(d_array2[id]);
  }
}

float
compute_ser(float2 *d_array, float2 *d_img, const size_t array_size)
{
  float *d_diff, *d_tmp, ser, diff_norm, img_norm;

  d_diff = (float*)safe_malloc(array_size * sizeof(float));
  d_tmp = (float*)safe_malloc(array_size * sizeof(float));

  arrayabs(d_diff, d_array, array_size);
  arrayabs(d_tmp, d_img, array_size);
  arrayadd(d_diff, d_diff, d_tmp, array_size, 1.f, -1.f);

  img_norm = serial_norm(d_tmp, array_size);

  diff_norm = serial_norm(d_diff, array_size);

  ser = -20.f*log10f(diff_norm/img_norm);

  free(d_diff);
  free(d_tmp);

  return ser;
}

void
tgv_cs(float2 *d_imgl, float2 *d_imgs, float2 *h_img, float2 *h_mask,
      const size_t N, const size_t rows, const size_t cols, const size_t ndyn,
      float alpha, float beta, float mu,
      float tau, float sigma, float reduction, int iter)
{
  // Read image and mask
  float2 *d_img, *d_imgz, *d_imgb, *d_mask;

  d_img = (float2*)safe_malloc(N * sizeof(float2));
  memcpy(d_img, h_img, N * sizeof(float2));

  d_mask = (float2*)safe_malloc(N * sizeof(float2));
  memcpy(d_mask, h_mask, N * sizeof(float2));

  // Scale the data to [0,1]
  float img_max = compute_maxmag(d_img, N);
  scaledata(d_img, N, 1.f / img_max);

  // Sample image using mask and generate zerofilled image
  d_imgz = (float2*)safe_malloc(N * sizeof(float2));
  d_imgb = (float2*)safe_malloc(N * sizeof(float2));

  fft2_init(rows, cols, ndyn);

  forward(d_imgb, d_img, d_mask, N, rows, cols);
  backward(d_imgz, d_imgb, d_mask, N, rows, cols);

  // Allocate arrays
  float2 *d_w; // Primal variables
  float2 *d_p, *d_q, *d_r; // Dual variables
  float2 *d_lbar, *d_sbar, *d_wbar; // Intermediate variables
  float2 *d_lold, *d_sold, *d_wold; // Old variables
  float2 *d_tmp; // Temporal variable (grad, grad_adj ect)

  d_w = (float2*)safe_malloc(3 * N * sizeof(float2));
  d_p = (float2*)safe_malloc(3 * N * sizeof(float2));
  d_q = (float2*)safe_malloc(6 * N *sizeof(float2));
  d_r = (float2*)safe_malloc(N * sizeof(float2));
  d_lbar = (float2*)safe_malloc(N * sizeof(float2));
  d_sbar = (float2*)safe_malloc(N * sizeof(float2));
  d_wbar = (float2*)safe_malloc(3 * N * sizeof(float2));
  d_lold = (float2*)safe_malloc(N * sizeof(float2));
  d_sold = (float2*)safe_malloc(N * sizeof(float2));
  d_wold = (float2*)safe_malloc(3 * N * sizeof(float2));
  d_tmp = (float2*)safe_malloc(12 * N * sizeof(float2));

  // Initialization for variables
  arrayreal(d_imgl, d_imgz, N);
  memset(d_imgs, 0, N * sizeof(float2));
  memset(d_w, 0, 3 * N * sizeof(float2));

  memcpy(d_sbar, d_imgs, N * sizeof(float2));
  memcpy(d_lbar, d_imgl, N * sizeof(float2));
  memcpy(d_wbar, d_w, 3 * N * sizeof(float2));

  memset(d_p, 0, 3 * N * sizeof(float2));
  memset(d_q, 0, 6 * N * sizeof(float2));
  memset(d_r, 0, N * sizeof(float2));

  memset(d_tmp, 0, 12 * N * sizeof(float2));

  // Initialization for alpha
  float alpha0 = sqrtf(2)*alpha;
  float alpha1 = alpha;

  float alpha00 = alpha0;
  float alpha10 = alpha1;
  float alpha01 = alpha0*reduction;
  float alpha11 = alpha1*reduction;

  // Run the main loop
  printf("Running recon ...\n");
  for (int i = 1; i <= iter; i++)
  {
    // update alpha
    alpha0 = compute_alpha(alpha00, alpha01, iter, i);
    alpha1 = compute_alpha(alpha10, alpha11, iter, i);

    memcpy(d_lold, d_imgl, N * sizeof(float2));
    memcpy(d_sold, d_imgs, N * sizeof(float2));
    memcpy(d_wold, d_w, 3 * N * sizeof(float2));

    // update r
    update_r(d_r, d_lbar, d_sbar, d_imgb, d_tmp, d_mask,
      sigma, N, rows, cols);

    // update p
    grad(d_tmp, d_sbar, N, rows, cols, ndyn, mu, 'x');
    grad(d_tmp+N, d_sbar, N, rows, cols, ndyn, mu, 'y');
    grad(d_tmp+2*N, d_sbar, N, rows, cols, ndyn, mu, 't');

    proj_p(d_p, d_tmp, d_wbar, N, sigma, alpha1);

    // update q
    grad_adj(d_tmp+3*N, d_wbar, N, rows, cols, ndyn, mu, 'x');
    grad_adj(d_tmp+4*N, d_wbar+N, N, rows, cols, ndyn, mu, 'y');
    grad_adj(d_tmp+5*N, d_wbar+2*N, N, rows, cols, ndyn, mu, 't');
    grad_adj(d_tmp+6*N, d_wbar, N, rows, cols, ndyn, mu, 'y');
    grad_adj(d_tmp+7*N, d_wbar+N, N, rows, cols, ndyn, mu, 'x');
    grad_adj(d_tmp+8*N, d_wbar+2*N, N, rows, cols, ndyn, mu, 'x');
    grad_adj(d_tmp+9*N, d_wbar, N, rows, cols, ndyn, mu, 't');
    grad_adj(d_tmp+10*N, d_wbar+N, N, rows, cols, ndyn, mu, 't');
    grad_adj(d_tmp+11*N, d_wbar+2*N, N, rows, cols, ndyn, mu, 'y');

    proj_q(d_q, d_tmp, N, sigma, alpha0);

    // update s
    backward(d_imgz, d_r, d_mask, N, rows, cols);

    grad_adj(d_tmp, d_p, N, rows, cols, ndyn, mu, 'x');
    grad_adj(d_tmp+N, d_p+N, N, rows, cols, ndyn, mu, 'y');
    grad_adj(d_tmp+2*N, d_p+2*N, N, rows, cols, ndyn, mu, 't');

    update_s(d_imgs, d_tmp, d_imgz, N, tau);

    // update w
    grad(d_tmp+3*N, d_q, N, rows, cols, ndyn, mu, 'x');
    grad(d_tmp+4*N, d_q+3*N, N, rows, cols, ndyn, mu, 'y');
    grad(d_tmp+5*N, d_q+4*N, N, rows, cols, ndyn, mu, 't');
    grad(d_tmp+6*N, d_q+3*N, N, rows, cols, ndyn, mu, 'x');
    grad(d_tmp+7*N, d_q+N, N, rows, cols, ndyn, mu, 'y');
    grad(d_tmp+8*N, d_q+5*N, N, rows, cols, ndyn, mu, 't');
    grad(d_tmp+9*N, d_q+4*N, N, rows, cols, ndyn, mu, 'x');
    grad(d_tmp+10*N, d_q+5*N, N, rows, cols, ndyn, mu, 'y');
    grad(d_tmp+11*N, d_q+2*N, N, rows, cols, ndyn, mu, 't');

    update_w(d_w, d_tmp, d_p, N, tau);

    // update l
    arrayadd(d_imgl, d_imgl, d_imgz, N, 1.f, -1.f*tau);

    nuclear_shrink(d_imgl, rows*cols, ndyn, beta);

    // update intermediate variables
    arrayadd(d_sbar, d_imgs, d_sold, N, 2.f, -1.f);
    arrayadd(d_wbar, d_w, d_wold, 3*N, 2.f, -1.f);
    arrayadd(d_lbar, d_imgl, d_lold, N, 2.f, -1.f);
  }

  // Compute SER
  float2 *d_imgr;
  d_imgr = (float2*)safe_malloc(N * sizeof(float2));

  arrayadd(d_imgr, d_imgl, d_imgs, N, 1.f, 1.f);
  backward(d_imgz, d_imgb, d_mask, N, rows, cols);

  float ser_imgz, ser_imgr;
  ser_imgz = compute_ser(d_imgz, d_img, N);
  ser_imgr = compute_ser(d_imgr, d_img, N);

  printf("The SER of zerofill: %.2f dB\n", ser_imgz);
  printf("The SER of recon:    %.2f dB\n", ser_imgr);

  // Free arrays and destroy handles
  free(d_img);
  free(d_imgb);
  free(d_imgz);
  free(d_imgr);
  free(d_mask);

  free(d_w);
  free(d_p);
  free(d_q);
  free(d_r);
  free(d_lbar);
  free(d_sbar);
  free(d_wbar);
  free(d_lold);
  free(d_sold);
  free(d_wold);
  free(d_tmp);


}

int
main (int argc, char *argv[])
{
    // Setup default values
    const char *in_img, *in_mask, *out_img;
    in_img = "../tgvnn-cuda/data/pincat.ra";
    in_mask = "../tgvnn-cuda/data/pincat_mask.ra";
    out_img = "pincat_recon.ra";

    float alpha = 0.004;
    float beta = 0.5;
    float sigma = 0.25;
    float tau = 0.25;
    float mu = 1.f;
    float reduction = 0.5; // No need to change this
    int iter = 500;

    // Read command line
    struct option long_options[] =
    {
        {"iter", 1, NULL, 'i'},
        {"alpha", 1, NULL, 'a'},
        {"beta", 1, NULL, 'b'},
        {"sigma", 1, NULL, 's'},
        {"tau", 1, NULL, 't'},
        {"mu", 1, NULL, 'm'},
        {"output", 1, NULL, 'o'},
        {"gridsize", 1, NULL, 'G'},
        {"blocksize", 1, NULL, 'B'},
        {"help", 0, 0, 'h'}
    };

    extern int optind;
    opterr = 0;
    int option_index = 0;
    int c;
    while ((c =
      getopt_long(argc, argv, "i:a:b:s:t:m:o:G:B:h",
        long_options, &option_index)) != -1)
    {
        switch (c)
        {
            case 'i':
                iter = atoi(optarg);
                break;
            case 'a':
                alpha = atof(optarg);
                break;
            case 'b':
                beta = atof(optarg);
                break;
            case 's':
                sigma = atof(optarg);
                break;
            case 't':
                tau = atof(optarg);
                break;
            case 'm':
                mu = atof(optarg);
                break;
            case 'o':
                out_img = optarg;
                break;
            case 'G':
                gridsize = atoi(optarg);
                break;
            case 'B':
                blocksize = atoi(optarg);
                break;
            case 'h':
            default:
                print_usage();
                return 1;
        }
    }

    int ra_count = 0;
    const char *tmp;
    while (optind <= argc-1)
    {
      tmp = argv[optind];

      if (strstr(tmp, ".ra") != NULL)
      {
        if (ra_count == 0)
        {
          in_img = tmp;
          ra_count ++;
          optind ++;
        }
        else if (ra_count == 1)
        {
          in_mask = tmp;
          ra_count ++;
          optind ++;
        }
        else
        {
          break;
        }
      }
      else
      {
        optind ++;
      }
    }

    // Read input data and mask
    printf("Reading input ...\n");
    printf("Input image: %s\n", in_img);
    printf("Input mask:  %s\n", in_mask);
    printf("gridsize:  %d\n", gridsize);
    printf("blocksize: %d\n", blocksize);
    printf("alpha: %.4f\n", alpha);
    printf("beta:  %.4f\n", beta);
    printf("sigma: %.4f\n", sigma);
    printf("tau:   %.4f\n", tau);
    printf("iter:  %d\n", iter);

    ra_t ra_img, ra_mask;

    ra_read(&ra_img, in_img);
    ra_read(&ra_mask, in_mask);

    if(ra_img.ndims < 3 || ra_mask.ndims != ra_img.ndims ||
       ra_img.eltype != RA_TYPE_COMPLEX || ra_mask.eltype != RA_TYPE_COMPLEX ||
       ra_img.elbyte != sizeof(float2) || ra_mask.elbyte != sizeof(float2) ||
       ra_mask.size != ra_img.size || iter < 0 || !isfinite(mu) || mu <= 0 ||
       !isfinite(alpha) || alpha <= 0 || !isfinite(beta) || beta < 0 ||
       !isfinite(sigma) || sigma <= 0 || !isfinite(tau) || tau <= 0)
      errx(1, "Invalid complex RA inputs or reconstruction parameters");
    for(size_t k=0;k<ra_img.ndims;++k)
      if(ra_img.dims[k]!=ra_mask.dims[k])
        errx(1, "Image and mask dimensions differ");
    for(size_t k=0;k<3;++k)
      if(ra_img.dims[k]<2 || ra_img.dims[k]>INT32_MAX)
        errx(1, "Reconstruction dimensions must be between 2 and INT32_MAX");

    float2 *h_img = (float2*)ra_img.data;
    float2 *h_mask = (float2*)ra_mask.data;

    size_t rows = ra_img.dims[0];
    size_t cols = ra_img.dims[1];
    size_t ndyn = ra_img.dims[2];
    size_t N = ndyn*rows*cols;

    printf("rows = %lu, cols = %lu, ndyn = %lu, N = %lu\n",
      rows, cols, ndyn, N);
    printf("\n");

    // Run TGV+NN

    float2 *d_imgl, *d_imgs;
    d_imgl = (float2*)safe_malloc(N * sizeof(float2));
    d_imgs = (float2*)safe_malloc(N * sizeof(float2));

    auto start = std::chrono::steady_clock::now();

    tgv_cs(d_imgl, d_imgs, h_img, h_mask, N, rows, cols, ndyn,
           alpha, beta, mu, tau, sigma, reduction, iter);

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Total execution time of tgv: %f (s)\n", time * 1e-9f);

    // Save results
    printf("Saving output ...\n");
    printf("Output: %s\n", out_img);

    float2 *h_out;
    h_out = (float2 *)safe_malloc(2 * N * sizeof(float2));
    memcpy(h_out, d_imgl, N * sizeof(float2));
    memcpy(h_out+N, d_imgs, N * sizeof(float2));
    save_rafile(h_out, out_img, rows, cols, ndyn, 2);

    // Free host memory. save_rafile already released its output buffer.
    ra_free(&ra_img);
    ra_free(&ra_mask);

    free(d_imgl);
    free(d_imgs);


    return 0;
}

