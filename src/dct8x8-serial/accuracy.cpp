// Independent double-precision cosine-matrix oracle; never used by the timed port.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "DCT8x8.h"

void DCT8x8(float *, const float *, unsigned int, unsigned int, unsigned int, int);

static double basis[8][8];

static void matrix(double *dst, const float *src, unsigned stride,
                   unsigned h, unsigned w, int dir)
{
    for (unsigned y = 0; y + 7 < h; y += 8)
        for (unsigned x = 0; x + 7 < w; x += 8) {
            double tmp[8][8];
            for (unsigned r = 0; r < 8; ++r)
                for (unsigned k = 0; k < 8; ++k) {
                    tmp[r][k] = 0;
                    for (unsigned c = 0; c < 8; ++c)
                        tmp[r][k] += src[(y+r)*stride+x+c] *
                            (dir == DCT_FORWARD ? basis[k][c] : basis[c][k]);
                }
            for (unsigned k = 0; k < 8; ++k)
                for (unsigned c = 0; c < 8; ++c) {
                    double v = 0;
                    for (unsigned r = 0; r < 8; ++r)
                        v += tmp[r][c] *
                            (dir == DCT_FORWARD ? basis[k][r] : basis[r][k]);
                    dst[(y+k)*stride+x+c] = v;
                }
        }
}

static bool check(unsigned w, unsigned h, unsigned stride, int pattern)
{
    const size_t n = (size_t)stride * h;
    std::vector<float> input(n, -1234), actual(n, -1234), source(n, -1234), back(n, -1234);
    std::vector<double> expected(n, -1234);
    srand(2009);
    for (unsigned y = 0; y < h; ++y)
        for (unsigned x = 0; x < w; ++x) {
            float v = (float)rand() / (float)RAND_MAX;
            if (pattern == 1) v = 1.0f;
            if (pattern == 2) v = (x % 8 == 0 && y % 8 == 0) ? 1.0f : 0.0f;
            if (pattern == 3) v = basis[3][y%8] * basis[5][x%8];
            input[(size_t)y*stride+x] = v;
        }
    bool ok = true;
    for (int dir : {DCT_FORWARD, DCT_INVERSE}) {
        DCT8x8(actual.data(), input.data(), stride, h, w, dir);
        DCT8x8CPU(source.data(), input.data(), stride, h, w, dir);
        matrix(expected.data(), input.data(), stride, h, w, dir);
        double err = 0, norm = 0, max_abs = 0;
        size_t bitdiff = 0, bad = 0;
        for (size_t i = 0; i < n; ++i) {
            bitdiff += std::memcmp(&actual[i], &source[i], sizeof(float)) != 0;
            const double delta = actual[i] - expected[i];
            err += delta * delta;
            norm += expected[i] * expected[i];
            max_abs = std::fmax(max_abs, std::fabs(delta));
            // Strict per-output bound, in addition to the original 1e-6 L2 gate.
            bad += !std::isfinite(actual[i]) ||
                std::fabs(delta) > 1e-6 * std::fmax(1.0, std::fabs(expected[i]));
        }
        const double rel = std::sqrt(err / norm);
        ok &= bitdiff == 0 && bad == 0 && rel < 1e-6;
        printf("%ux%u stride=%u pattern=%d dir=%d outputs=%zu source_bitdiff=%zu matrix_bad=%zu L2=%.9g max_abs=%.9g\n",
               w,h,stride,pattern,dir,n,bitdiff,bad,rel,max_abs);
        if (dir == DCT_FORWARD && pattern == 1)
            for (unsigned y=0; y+7<h; y+=8)
                for (unsigned x=0; x+7<w; x+=8)
                    for (unsigned r=0;r<8;++r)
                        for (unsigned c=0;c<8;++c)
                            ok &= std::fabs(actual[(y+r)*stride+x+c] -
                                ((r==0 && c==0) ? 8.0 : 0.0)) < 1e-6;
        if (dir == DCT_FORWARD && pattern == 3)
            for (unsigned y=0; y+7<h; y+=8)
                for (unsigned x=0; x+7<w; x+=8)
                    for (unsigned r=0;r<8;++r)
                        for (unsigned c=0;c<8;++c)
                            ok &= std::fabs(actual[(y+r)*stride+x+c] -
                                ((r==3 && c==5) ? 1.0 : 0.0)) < 1e-6;
        DCT8x8(back.data(), actual.data(), stride, h, w,
                dir == DCT_FORWARD ? DCT_INVERSE : DCT_FORWARD);
        for (unsigned y=0; y<h; ++y)
            for (unsigned x=0; x<stride; ++x) {
                const bool covered = y < h/8*8 && x < w/8*8;
                ok &= std::fabs(back[(size_t)y*stride+x] -
                    (covered ? input[(size_t)y*stride+x] : -1234.0f)) < 1e-6;
            }
    }
    return ok;
}

int main(int argc, char **argv)
{
    (void)argv;
    const double pi = std::acos(-1.0);
    for (int k=0; k<8; ++k)
        for (int x=0; x<8; ++x)
            basis[k][x] = (k == 0 ? std::sqrt(1.0/8) : 0.5) *
                std::cos(pi*(2*x+1)*k/16);
    bool ok = true;
    if (argc == 2) ok &= check(8192,8192,8192,0);
    else {
        for (int pattern=0;pattern<4;++pattern) {
            ok &= check(8,8,8,pattern);
            ok &= check(40,24,47,pattern);
            ok &= check(65,35,71,pattern);
            ok &= check(128,64,128,pattern);
        }
    }
    puts(ok ? "accuracy PASS" : "accuracy FAIL");
    return ok ? 0 : 1;
}
