/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include <algorithm>
#include <cmath>
static void add_charge(float* p, float value) { *p += value; }

void copy_to_fft_input(
    float*  fft_input,
    const    float* w_coefficients_serial,
    const int n_fft_coeffs,
    const int n_fft_coeffs_half,
    const int n_terms)
{
    int i, j;
    int tid;
    for (tid = 0; tid < n_terms * n_fft_coeffs_half * n_fft_coeffs_half; ++tid) {

    int current_term = tid / (n_fft_coeffs_half * n_fft_coeffs_half);
    int current_loc  = tid % (n_fft_coeffs_half * n_fft_coeffs_half);

    i = current_loc / n_fft_coeffs_half;
    j = current_loc % n_fft_coeffs_half;

    fft_input[current_term * (n_fft_coeffs * n_fft_coeffs) + i * n_fft_coeffs + j] = w_coefficients_serial[current_term + current_loc * n_terms];
}
}

void copy_from_fft_output(
    float*  y_tilde_values,
    const    float* fft_output,
    const int n_fft_coeffs,
    const int n_fft_coeffs_half,
    const int n_terms)
{
    int i, j;
    int tid;
    for (tid = 0; tid < n_terms * n_fft_coeffs_half * n_fft_coeffs_half; ++tid) {

    int current_term = tid / (n_fft_coeffs_half * n_fft_coeffs_half);
    int current_loc  = tid % (n_fft_coeffs_half * n_fft_coeffs_half);

    i = current_loc / n_fft_coeffs_half + n_fft_coeffs_half;
    j = current_loc % n_fft_coeffs_half + n_fft_coeffs_half;

    y_tilde_values[current_term + n_terms * current_loc] = fft_output[current_term * (n_fft_coeffs * n_fft_coeffs) + i * n_fft_coeffs + j] / (float)(n_fft_coeffs * n_fft_coeffs);
}
}

void compute_point_box_idx(
    int*    point_box_idx,
    float*  x_in_box,
    float*  y_in_box,
    const float* const xs,
    const float* const ys,
    const float* const box_lower_bounds,
    const float min_coord,
    const float box_width,
    const int n_boxes,
    const int n_total_boxes,
    const int N)
{
    int tid;
    for (tid = 0; tid < N; ++tid) {

    int x_idx = (int)((xs[tid] - min_coord) / box_width);
    int y_idx = (int)((ys[tid] - min_coord) / box_width);

    x_idx = std::max(0, x_idx);
    x_idx = std::min((int)(n_boxes - 1), x_idx);

    y_idx = std::max(0, y_idx);
    y_idx = std::min((int)(n_boxes - 1), y_idx);

    int box_idx = y_idx * n_boxes + x_idx;
    point_box_idx[tid] = box_idx;

    x_in_box[tid] = (xs[tid] - box_lower_bounds[box_idx])                 / box_width;
    y_in_box[tid] = (ys[tid] - box_lower_bounds[n_total_boxes + box_idx]) / box_width;
}
}

void interpolate_serial(
    float*  interpolated_values,
    const    float* const y_in_box,
    const    float* const y_tilde_spacings,
    const    float* const denominator,
    const int n_interpolation_points,
    const int N)
{
    int tid, i, j, k;
    float value, ybox_i;

    for (tid = 0; tid < N * n_interpolation_points; ++tid) {

    i = tid % N;
    j = tid / N;

    value = 1;
    ybox_i = y_in_box[i];

    for (k = 0; k < n_interpolation_points; k++) {
        if (j != k) {
            value *= ybox_i - y_tilde_spacings[k];
        }
    }

    interpolated_values[j * N + i] = value / denominator[j];
}
}

void compute_interpolated_indices(
          float*  w_coefficients_serial,
    const int*   const point_box_indices,
    const float* const chargesQij,
    const float* const x_interpolated_values,
    const float* const y_interpolated_values,
    const int N,
    const int n_interpolation_points,
    const int n_boxes,
    const int n_terms)
{
    int tid, current_term, i, interp_i, interp_j, box_idx, box_i, box_j, idx;
    for (tid = 0; tid < n_terms * n_interpolation_points * n_interpolation_points * N; ++tid) {

    current_term = tid % n_terms;
    i = (tid / n_terms) % N;
    interp_j = ((tid / n_terms) / N) % n_interpolation_points;
    interp_i = ((tid / n_terms) / N) / n_interpolation_points;

    box_idx = point_box_indices[i];
    box_i = box_idx % n_boxes;
    box_j = box_idx / n_boxes;

    idx = (box_i * n_interpolation_points  + interp_i) * (n_boxes * n_interpolation_points) +
          (box_j * n_interpolation_points) + interp_j;

    add_charge(
        w_coefficients_serial + idx * n_terms + current_term,
        x_interpolated_values[i + interp_i * N] * y_interpolated_values[i + interp_j * N] * chargesQij[i * n_terms + current_term]);
}
}

void compute_potential_indices(
          float*  potentialsQij,
    const int*   const point_box_indices,
    const float* const y_tilde_values,
    const float* const x_interpolated_values,
    const float* const y_interpolated_values,
    const int N,
    const int n_interpolation_points,
    const int n_boxes,
    const int n_terms)
{
    int tid, current_term, i, interp_i, interp_j, box_idx, box_i, box_j, idx;
    for (tid = 0; tid < n_terms * n_interpolation_points * n_interpolation_points * N; ++tid) {

    current_term = tid % n_terms;
    i = (tid / n_terms) % N;
    interp_j = ((tid / n_terms) / N) % n_interpolation_points;
    interp_i = ((tid / n_terms) / N) / n_interpolation_points;

    box_idx = point_box_indices[i];
    box_i = box_idx % n_boxes;
    box_j = box_idx / n_boxes;

    idx = (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
          (box_j * n_interpolation_points) + interp_j;

    add_charge(
        potentialsQij + i * n_terms + current_term,
        x_interpolated_values[i + interp_i * N] * y_interpolated_values[i + interp_j * N] * y_tilde_values[idx * n_terms + current_term]);
}
}

float squared_cauchy_2d(float x1, float x2, float y1, float y2)
{
    return powf(1.0f + (x1 - y1) * (x1 - y1) + (x2 - y2) * (x2 - y2), -2.f);
}

void compute_kernel_tilde(
    float*  kernel_tilde,   // 780 x 780
    const    float x_min,
    const    float y_min,
    const    float h,
    const    int   n_interpolation_points_1d,    // 390
    const    int   n_fft_coeffs)                 // 390 x 2 = 780
{
    int tid, i, j;
    float tmp;
    for (tid = 0; tid < n_interpolation_points_1d * n_interpolation_points_1d; ++tid) {

    i = tid / n_interpolation_points_1d;
    j = tid % n_interpolation_points_1d;

    // TODO: Possibly issuing a memory pre-fetch here could help the code.
    tmp = squared_cauchy_2d(y_min + h / 2, x_min + h / 2, y_min + h / 2 + i * h, x_min + h / 2 + j * h);
    kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
}
}

void compute_upper_and_lower_bounds(
    float*  box_upper_bounds,
    float*  box_lower_bounds,
    const    float box_width,
    const    float x_min,
    const    float y_min,
    const    int   n_boxes,
    const    int   n_total_boxes)
{
    int tid, i, j;
    for (tid = 0; tid < n_boxes * n_boxes; ++tid) {

    i = tid / n_boxes;
    j = tid % n_boxes;

    box_lower_bounds[i * n_boxes + j] =  j      * box_width + x_min;
    box_upper_bounds[i * n_boxes + j] = (j + 1) * box_width + x_min;

    box_lower_bounds[n_total_boxes + i * n_boxes + j] =  i      * box_width + y_min;
    box_upper_bounds[n_total_boxes + i * n_boxes + j] = (i + 1) * box_width + y_min;
}
}

// real to complex

