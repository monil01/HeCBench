/* Copyright (c) 2021-2022 Intel Corporation
 * Licensed under the Apache License, Version 2.0; see NOTICE.
 * Plain host translation of the complete loss_bwd_cpu reference.
 */
#include "problem.h"
#include "half.h"
#include <cmath>

void backward(const Problem &p, Output &output, float *sums)
{
    const std::size_t plane = std::size_t(p.width) * p.height;
    if (p.precision == FP16) {
        for (int b = 0; b < p.batch; ++b)
            for (int c = 0; c < p.width; ++c)
                for (int h = 0; h < p.height; ++h) {
                    const std::size_t j = std::size_t(b) * p.height + h;
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    output.half[i] = p.target[j] == c ?
                        half_from_float((-half_to_float(p.hg[j]) * half_to_float(p.hw[j])) +
                            (p.mask[j] ? -half_to_float(p.hn[j]) * half_to_float(p.hw[j]) : 0.f)) : 0;
                }
        for (int b = 0; b < p.batch; ++b)
            for (int h = 0; h < p.height; ++h) {
                float sum = 0.f;
                for (int c = 0; c < p.width; ++c) {
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    sum += half_to_float(output.half[i]) * half_to_float(p.hp[i]);
                }
                sums[std::size_t(b) * p.height + h] = sum;
            }
        for (int b = 0; b < p.batch; ++b)
            for (int c = 0; c < p.width; ++c)
                for (int h = 0; h < p.height; ++h) {
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    output.half[i] = half_from_float(half_to_float(output.half[i]) -
                        std::exp(half_to_float(p.hp[i])) * sums[std::size_t(b) * p.height + h]);
                }
    } else if (p.precision == FP32) {
        for (int b = 0; b < p.batch; ++b)
            for (int c = 0; c < p.width; ++c)
                for (int h = 0; h < p.height; ++h) {
                    const std::size_t j = std::size_t(b) * p.height + h;
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    output.single[i] = p.target[j] == c ? (-p.fg[j] * p.fw[j]) +
                        (p.mask[j] ? -p.fn[j] * p.fw[j] : 0.f) : 0.f;
                }
        for (int b = 0; b < p.batch; ++b)
            for (int h = 0; h < p.height; ++h) {
                float sum = 0.f;
                for (int c = 0; c < p.width; ++c) {
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    sum += output.single[i] * p.fp[i];
                }
                sums[std::size_t(b) * p.height + h] = sum;
            }
        for (int b = 0; b < p.batch; ++b)
            for (int c = 0; c < p.width; ++c)
                for (int h = 0; h < p.height; ++h) {
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    output.single[i] -= std::exp(p.fp[i]) * sums[std::size_t(b) * p.height + h];
                }
    } else {
        for (int b = 0; b < p.batch; ++b)
            for (int c = 0; c < p.width; ++c)
                for (int h = 0; h < p.height; ++h) {
                    const std::size_t j = std::size_t(b) * p.height + h;
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    output.real[i] = p.target[j] == c ? (-p.dg[j] * p.dw[j]) +
                        (p.mask[j] ? -p.dn[j] * p.dw[j] : 0.) : 0.;
                }
        for (int b = 0; b < p.batch; ++b)
            for (int h = 0; h < p.height; ++h) {
                float sum = 0.f;
                for (int c = 0; c < p.width; ++c) {
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    sum += output.real[i] * p.dp[i];
                }
                sums[std::size_t(b) * p.height + h] = sum;
            }
        for (int b = 0; b < p.batch; ++b)
            for (int c = 0; c < p.width; ++c)
                for (int h = 0; h < p.height; ++h) {
                    const std::size_t i = std::size_t(b) * plane + std::size_t(c) * p.height + h;
                    output.real[i] -= std::exp(p.dp[i]) * sums[std::size_t(b) * p.height + h];
                }
    }
}
