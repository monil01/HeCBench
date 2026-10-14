/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include "DCT8x8.h"


inline void DCT8(float *D){
    float X07P = D[0] + D[7];
    float X16P = D[1] + D[6];
    float X25P = D[2] + D[5];
    float X34P = D[3] + D[4];

    float X07M = D[0] - D[7];
    float X61M = D[6] - D[1];
    float X25M = D[2] - D[5];
    float X43M = D[4] - D[3];

    float X07P34PP = X07P + X34P;
    float X07P34PM = X07P - X34P;
    float X16P25PP = X16P + X25P;
    float X16P25PM = X16P - X25P;

    D[0] = C_norm * (X07P34PP + X16P25PP);
    D[2] = C_norm * (C_b * X07P34PM + C_e * X16P25PM);
    D[4] = C_norm * (X07P34PP - X16P25PP);
    D[6] = C_norm * (C_e * X07P34PM - C_b * X16P25PM);

    D[1] = C_norm * (C_a * X07M - C_c * X61M + C_d * X25M - C_f * X43M);
    D[3] = C_norm * (C_c * X07M + C_f * X61M - C_a * X25M + C_d * X43M);
    D[5] = C_norm * (C_d * X07M + C_a * X61M + C_f * X25M - C_c * X43M);
    D[7] = C_norm * (C_f * X07M + C_d * X61M + C_c * X25M + C_a * X43M);
}

inline void IDCT8(float *D){
    float Y04P   = D[0] + D[4];
    float Y2b6eP = C_b * D[2] + C_e * D[6];

    float Y04P2b6ePP = Y04P + Y2b6eP;
    float Y04P2b6ePM = Y04P - Y2b6eP;
    float Y7f1aP3c5dPP = C_f * D[7] + C_a * D[1] + C_c * D[3] + C_d * D[5];
    float Y7a1fM3d5cMP = C_a * D[7] - C_f * D[1] + C_d * D[3] - C_c * D[5];

    float Y04M   = D[0] - D[4];
    float Y2e6bM = C_e * D[2] - C_b * D[6];

    float Y04M2e6bMP = Y04M + Y2e6bM;
    float Y04M2e6bMM = Y04M - Y2e6bM;
    float Y1c7dM3f5aPM = C_c * D[1] - C_d * D[7] - C_f * D[3] - C_a * D[5];
    float Y1d7cP3a5fMM = C_d * D[1] + C_c * D[7] - C_a * D[3] + C_f * D[5];

    D[0] = C_norm * (Y04P2b6ePP + Y7f1aP3c5dPP);
    D[7] = C_norm * (Y04P2b6ePP - Y7f1aP3c5dPP);
    D[4] = C_norm * (Y04P2b6ePM + Y7a1fM3d5cMP);
    D[3] = C_norm * (Y04P2b6ePM - Y7a1fM3d5cMP);

    D[1] = C_norm * (Y04M2e6bMP + Y1c7dM3f5aPM);
    D[5] = C_norm * (Y04M2e6bMM - Y1d7cP3a5fMM);
    D[2] = C_norm * (Y04M2e6bMM + Y1d7cP3a5fMM);
    D[6] = C_norm * (Y04M2e6bMP - Y1c7dM3f5aPM);
}


// Preserve the source 32 x 16 tile and its horizontal-then-vertical
// dependency order. Each phase visits all 64 logical source threads before
// the next phase reads shared tile storage.
void DCT8x8(float *dst, const float *src, unsigned int stride,
            unsigned int imageH, unsigned int imageW, int dir)
{
    for (unsigned int by = 0; by < imageH; by += BLOCK_Y) {
        for (unsigned int bx = 0; bx < imageW; bx += BLOCK_X) {
            float tile[BLOCK_Y * (BLOCK_X + 1)];
            for (unsigned int ly = 0; ly < BLOCK_Y; ly += BLOCK_SIZE) {
                if (by + ly + BLOCK_SIZE > imageH) continue;
                for (unsigned int lx = 0; lx < BLOCK_X; ++lx) {
                    if (bx + (lx & ~(BLOCK_SIZE - 1)) + BLOCK_SIZE > imageW) continue;
                    for (unsigned int i = 0; i < BLOCK_SIZE; ++i)
                        tile[(ly + i) * (BLOCK_X + 1) + lx] =
                            src[(by + ly + i) * stride + bx + lx];
                }
            }
            for (unsigned int ly = 0; ly < BLOCK_Y; ly += BLOCK_SIZE) {
                if (by + ly + BLOCK_SIZE > imageH) continue;
                for (unsigned int lx = 0; lx < BLOCK_X; ++lx) {
                    const unsigned int mod = lx & (BLOCK_SIZE - 1);
                    if (bx + lx - mod + BLOCK_SIZE > imageW) continue;
                    float *row = &tile[(ly + mod) * (BLOCK_X + 1) + lx - mod];
                    float D[8];
                    for (unsigned int i = 0; i < BLOCK_SIZE; ++i) D[i] = row[i];
                    if (dir == DCT_FORWARD) DCT8(D); else IDCT8(D);
                    for (unsigned int i = 0; i < BLOCK_SIZE; ++i) row[i] = D[i];
                }
            }
            for (unsigned int ly = 0; ly < BLOCK_Y; ly += BLOCK_SIZE) {
                if (by + ly + BLOCK_SIZE > imageH) continue;
                for (unsigned int lx = 0; lx < BLOCK_X; ++lx) {
                    if (bx + (lx & ~(BLOCK_SIZE - 1)) + BLOCK_SIZE > imageW) continue;
                    float D[8];
                    for (unsigned int i = 0; i < BLOCK_SIZE; ++i)
                        D[i] = tile[(ly + i) * (BLOCK_X + 1) + lx];
                    if (dir == DCT_FORWARD) DCT8(D); else IDCT8(D);
                    for (unsigned int i = 0; i < BLOCK_SIZE; ++i)
                        dst[(by + ly + i) * stride + bx + lx] = D[i];
                }
            }
        }
    }
}
