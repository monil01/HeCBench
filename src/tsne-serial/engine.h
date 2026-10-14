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
// Plain serial translation of the checked-in CUDA FIt-SNE benchmark.
#pragma once
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "options.h"
#include "interpolation.inc"

using Complex = std::complex<float>;
using Floats = std::vector<float>;
const float PI = 3.14159265358979f;

// Cached twiddles use precisely the source's float angle and multiplication.
// These are direct DFTs, not an FFT or a different repulsion approximation.
struct DFT {
    int size;
    std::vector<Complex> twiddles;
    explicit DFT(int n) : size(n), twiddles(size_t(n)*n) {
        for (int i=0; i<n; ++i) {
            float angle = -2.0f * PI * (float(i)/float(n));
            for (int k=0; k<n; ++k)
                twiddles[size_t(i)*n+k] = Complex(std::cos(angle*k), std::sin(angle*k));
        }
    }
    void forward_real(const float* in, Complex* out) const {
        for (int j=0; j<size; ++j) for (int i=0; i<size; ++i) {
            Complex sum=0.0f;
            for (int k=0; k<size; ++k)
                sum = sum + in[j*size+k]*twiddles[size_t(i)*size+k];
            out[i*size+j]=sum;
        }
    }
    void forward_half(const Complex* in, Complex* out) const {
        const int half=size/2+1;
        for (int j=0; j<half; ++j) for (int i=0; i<size; ++i) {
            Complex sum=0.0f;
            for (int k=0; k<size; ++k)
                sum = sum + in[j*size+k]*twiddles[size_t(i)*size+k];
            out[i*half+j]=sum;
        }
    }
    void inverse_half(const Complex* in, Complex* out) const {
        const int half=size/2+1;
        for (int j=0; j<size; ++j) for (int i=0; i<size; ++i) {
            Complex sum=0.0f;
            for (int k=0; k<half; ++k)
                sum += in[j*half+k]*std::conj(twiddles[size_t(i)*size+k]);
            for (int k=half; k<size; ++k)
                sum += std::conj(in[((size-j)%size)*half+(size-k)%size])*
                       std::conj(twiddles[size_t(i)*size+k]);
            out[i*size+j]=sum;
        }
    }
    void inverse_real(const Complex* in, float* out) const {
        for (int j=0; j<size; ++j) for (int i=0; i<size; ++i) {
            float sum=0.0f;
            for (int k=0; k<size; ++k)
                sum = sum + (in[j*size+k]*std::conj(twiddles[size_t(i)*size+k])).real();
            out[i*size+j]=sum;
        }
    }
};

Floats probabilities(const Floats& distances, int n, int neighbors, float target, float epsilon) {
    Floats p(distances.size()), beta(n,1.0f), lower(n,-FLT_MAX), upper(n,FLT_MAX), sums(n);
    for (int iteration=0; iteration<200; ++iteration) {
        bool all_found=true;
        for (int i=0; i<n; ++i) {
            float entropy=0.0f, sum=0.0f;
            for (int j=0; j<neighbors; ++j) {
                size_t pos=size_t(i)*neighbors+j;
                float value=(j==0 && distances[pos]==0.0f) ? 0.0f : std::exp(-beta[i]*distances[pos]);
                p[pos]=value;
                sum+=value;
                entropy += value==0.0f ? 0.0f : value*std::log(value);
            }
            sums[i]=sum;
            float diff=(-entropy/sum)+std::log(sum)-std::log(target);
            bool found=diff<epsilon && -diff<epsilon;
            all_found=all_found && found;
            if (!found) {
                if (diff>0.0f) {
                    lower[i]=beta[i];
                    beta[i]=(upper[i]==FLT_MAX || upper[i]==-FLT_MAX) ? beta[i]*2.0f : (beta[i]+upper[i])/2.0f;
                } else {
                    upper[i]=beta[i];
                    beta[i]=(lower[i]==-FLT_MAX || lower[i]==FLT_MAX) ? beta[i]/2.0f : (beta[i]+lower[i])/2.0f;
                }
            }
        }
        if (all_found) break;
    }
    // Source BroadcastMatrixVector always dispatches BroadcastColumnVector,
    // even with axis=1. Preserve this executed behavior (not idealized t-SNE).
    for (size_t pos=0; pos<p.size(); ++pos) p[pos]/=sums[pos%neighbors];
    return p;
}

Floats symmetrize(const Floats& p, const std::vector<int>& indices, int n, int neighbors) {
    Floats symmetric(p.size());
    for (size_t pos=0; pos<p.size(); ++pos) {
        int i=int(pos/neighbors), j=indices[pos];
        float value=p[pos];
        for (int r=j*neighbors; r<(j+1)*neighbors; ++r)
            value+=indices[r]==i ? p[r] : 0.0f;
        symmetric[pos]=value/(2.0f*n);
    }
    return symmetric;
}

struct Nbody {
    int n, boxes, side, full, area, packed;
    DFT dft;
    std::vector<int> box_indices;
    Floats lower, upper, kernel, charges, xin, yin, xinterp, yinterp, weights,
           nodes, potentials, fft_input, fft_output;
    std::vector<Complex> kernel_frequency, frequency, scratch;
    float spacings[3], denominators[3];
    explicit Nbody(int points, int box_count=130)
        : n(points), boxes(box_count), side(3*boxes), full(2*side), area(full*full), packed(full*(full/2+1)),
          dft(full), box_indices(n), lower(2*boxes*boxes), upper(lower.size()), kernel(area,0.0f),
          charges(4*n), xin(n), yin(n), xinterp(3*n), yinterp(3*n), weights(4*side*side),
          nodes(weights.size()), potentials(4*n), fft_input(4*area,0.0f), fft_output(4*area),
          kernel_frequency(area), frequency(4*packed), scratch(area) {
        float h=1.0f/3.0f;
        spacings[0]=h/2;
        for (int i=1; i<3; ++i) spacings[i]=spacings[i-1]+h;
        for (int i=0; i<3; ++i) {
            denominators[i]=1;
            for (int j=0; j<3; ++j) if (i!=j) denominators[i]*=spacings[i]-spacings[j];
        }
    }
    void evaluate(const Floats& points, float minimum, float maximum) {
        std::fill(weights.begin(),weights.end(),0.0f);
        std::fill(potentials.begin(),potentials.end(),0.0f);
        for (int i=0; i<n; ++i) {
            float x=points[i], y=points[n+i];
            charges[4*i]=1; charges[4*i+1]=x; charges[4*i+2]=y; charges[4*i+3]=x*x+y*y;
        }
        float width=(maximum-minimum)/float(boxes);
        if (!(width>0) || !std::isfinite(width)) throw std::runtime_error("Invalid interpolation extent");
        compute_upper_and_lower_bounds(upper.data(),lower.data(),width,minimum,minimum,boxes,boxes*boxes);
        compute_kernel_tilde(kernel.data(),minimum,minimum,width/3.0f,side,full);
        dft.forward_real(kernel.data(),scratch.data());
        dft.forward_half(scratch.data(),kernel_frequency.data());
        compute_point_box_idx(box_indices.data(),xin.data(),yin.data(),points.data(),points.data()+n,
                              lower.data(),minimum,width,boxes,boxes*boxes,n);
        interpolate_serial(xinterp.data(),xin.data(),spacings,denominators,3,n);
        interpolate_serial(yinterp.data(),yin.data(),spacings,denominators,3,n);
        compute_interpolated_indices(weights.data(),box_indices.data(),charges.data(),xinterp.data(),yinterp.data(),n,3,boxes,4);
        copy_to_fft_input(fft_input.data(),weights.data(),full,side,4);
        for (int term=0; term<4; ++term) {
            dft.forward_real(fft_input.data()+term*area,scratch.data());
            dft.forward_half(scratch.data(),frequency.data()+term*packed);
        }
        for (int term=0; term<4; ++term) for (int i=0; i<packed; ++i)
            frequency[term*packed+i] *= Complex(1.0f)*kernel_frequency[i];
        for (int term=0; term<4; ++term) {
            dft.inverse_half(frequency.data()+term*packed,scratch.data());
            dft.inverse_real(scratch.data(),fft_output.data()+term*area);
        }
        copy_from_fft_output(nodes.data(),fft_output.data(),full,side,4);
        compute_potential_indices(potentials.data(),box_indices.data(),nodes.data(),xinterp.data(),yinterp.data(),n,3,boxes,4);
    }
};

float repulsion(Floats& forces, const Floats& points, const Floats& potentials, int n) {
    float sum=0.0f;
    for (int i=0; i<n; ++i) {
        float x=points[i], y=points[n+i];
        const float* phi=potentials.data()+4*i;
        sum+=(1+x*x+y*y)*phi[0]-2*(x*phi[1]+y*phi[2])+phi[3];
        forces[i]=x*phi[0]-phi[1]; forces[n+i]=y*phi[0]-phi[2];
    }
    return sum-n;
}
void attraction(Floats& forces, const Floats& points, const Floats& p, const std::vector<int>& indices, int n, int neighbors) {
    for (int i=0; i<n; ++i) {
        float ax=0.0f, ay=0.0f;
        for (int r=i*neighbors; r<(i+1)*neighbors; ++r) {
            int j=indices[r];
            float dx=points[i]-points[j], dy=points[n+i]-points[n+j];
            float pq=p[r]/(1+dx*dx+dy*dy);
            ax+=pq*dx; ay+=pq*dy;
        }
        forces[i]=ax; forces[n+i]=ay;
    }
}
float integrate(Floats& points, Floats& attr, Floats& rep, Floats& gains, Floats& velocity,
                float eta, float normalization, float momentum, float exaggeration) {
    for (size_t i=0; i<points.size(); ++i) {
        float gradient=exaggeration*attr[i]-rep[i]/normalization;
        float gain=std::signbit(gradient)!=std::signbit(velocity[i]) ? gains[i]+0.2f : gains[i]*0.8f;
        gain=gain<0.01f ? 0.01f : gain;
        float update=momentum*velocity[i]-eta*gain*gradient;
        points[i]+=update; velocity[i]=update; gains[i]=gain; attr[i]=0.0f; rep[i]=0.0f;
    }
    float norm=0.0f;
    for (float value:velocity) norm+=value*value;
    return std::sqrt(norm);
}

namespace tsne {
double RunTsne(Options& opt) {
    if (!opt.validate()) { std::cout << "E: Invalid options file. Terminating." << std::endl; return 0.0; }
    int n=opt.num_points, neighbors=std::min(opt.num_neighbors,n);
    if (n<=0 || neighbors<=0 || opt.num_dims<=0) throw std::runtime_error("Invalid dimensions");
    double excluded_ms=0.0;
    Floats distances(size_t(n)*neighbors);
    std::vector<int> indices(distances.size());
    if (opt.verbosity>0) std::cout << "done.\nKNN Load...\n" << std::flush;
    auto begin=std::chrono::steady_clock::now();
    std::cout << "num_points: " << n << "\nnum_dims: " << opt.num_dims << "\nnum_near_neighbors: " << neighbors << std::endl;
    const char* folder="./data/";
    std::ifstream distances_file(std::string(folder)+"mnist_faissed/distances",std::ios::binary);
    if (!distances_file) {
        folder="../tsne-cuda/data/";
        distances_file.open(std::string(folder)+"mnist_faissed/distances",std::ios::binary);
    }
    std::ifstream indices_file(std::string(folder)+"mnist_faissed/indices",std::ios::binary);
    for (size_t r=0; r<distances.size(); ++r) {
        int64_t index=0;
        if (!distances_file.read(reinterpret_cast<char*>(&distances[r]),4)) throw std::runtime_error("E: distance file read error.");
        if (!indices_file.read(reinterpret_cast<char*>(&index),8)) throw std::runtime_error("E: index file read error.");
        if (index<0 || index>=n) throw std::runtime_error("Neighbor index outside point range");
        indices[r]=int(index);
        if (!std::isfinite(distances[r])) throw std::runtime_error("Invalid distance");
    }
    excluded_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    float max_abs=0.0f;
    for (float d:distances) max_abs=std::max(max_abs,std::abs(d));
    for (float& d:distances) d/=max_abs;
    if (opt.verbosity>0) std::cout << "done.\nComputing Pij matrix... " << std::endl;
    Floats p=probabilities(distances,n,neighbors,opt.perplexity,opt.perplexity_search_epsilon);
    p=symmetrize(p,indices,n,neighbors);
    if (opt.verbosity>0) std::cout << "done.\nInitializing low dim points... " << std::flush;
    Floats points(2*n), gains(2*n,1.0f), velocity(2*n,0.0f), attr(2*n), rep(2*n);
    begin=std::chrono::steady_clock::now();
    if (opt.initialization!=GAUSSIAN) throw std::runtime_error("E: Invalid initialization type specified.");
    std::ifstream point_file(std::string(folder)+"points.txt");
    for (float& point:points) if (!(point_file>>point)) throw std::runtime_error("Can't read points file");
    float extra;
    if (point_file>>extra) throw std::runtime_error("Number of data points read: exceeds expected count. That is incorrect");
    excluded_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    Nbody body(n);
    if (opt.verbosity>0) std::cout << "done." << std::endl;
    float momentum=opt.pre_exaggeration_momentum, exaggeration=opt.early_exaggeration, normalization=0.0f;
    for (int step=0; step!=opt.iterations; ++step) {
        if (step==opt.force_magnify_iters) { momentum=opt.post_exaggeration_momentum; exaggeration=1.0f; }
        auto bounds=std::minmax_element(points.begin(),points.end());
        float minimum=*bounds.first, maximum=*bounds.second;
        if (step<30) std::cout << "step: " << step << " min_coord: " << minimum << " max_coord: " << maximum
                              << "\n box_width: " << (maximum-minimum)/130.0f << std::endl;
        body.evaluate(points,minimum,maximum);
        normalization=repulsion(rep,points,body.potentials,n);
        attraction(attr,points,p,indices,n,neighbors);
        float norm=integrate(points,attr,rep,gains,velocity,opt.learning_rate,normalization,momentum,exaggeration);
        if (norm<opt.min_gradient_norm) { if (opt.verbosity>=1) std::cout << "Reached minimum gradient norm: " << norm << std::endl; break; }
        if (opt.verbosity>=1 && step%opt.print_interval==0) std::cout << "[Step " << step << "] Avg. Gradient Norm: " << norm << std::endl;
    }
    if (opt.get_dump_points()) {
        begin=std::chrono::steady_clock::now();
        std::ofstream output(opt.get_dump_file());
        if (!output) throw std::runtime_error("Can't write output file");
        output << n << " " << 2 << std::endl;
        for (int i=0; i<n; ++i) output << points[i] << " " << points[n+i] << std::endl;
        excluded_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    }
    opt.trained=true; opt.trained_norm=normalization;
    std::cout << "time to subtract from total: " << excluded_ms/1e3 << " s\n";
    return excluded_ms;
}
}
