// Modified serial kernels from quantVLLM-cuda/main.cu (Apache-2.0).
#include "quant.h"

// Float32 arithmetic throughout, no FMA contraction or fast math.
void compute(int mode, const float* input, int8_t* out, int tokens, int hidden,
                    float* scales, int32_t* azps) {
    if (mode < 2) {
        const size_t n = static_cast<size_t>(tokens)*hidden;
        for (size_t i = 0; i < n; ++i) {
            const float val = input[i] / 0.1f;
            out[i] = mode == 0 ? i8_rn(val) : i8(static_cast<int64_t>(i32_rn(val))+54);
        }
        return;
    }
    for (int t = 0; t < tokens; ++t) {
        const float* row = input + static_cast<size_t>(t)*hidden;
        int8_t* dst = out + static_cast<size_t>(t)*hidden;
        if (mode == 2) {
            float absmax = 0.f;
            for (int k = 0; k < hidden; ++k) {
                const float a = row[k] > 0.f ? row[k] : -row[k];
                absmax = a > absmax ? a : absmax;
            }
            if (!(absmax > 0.f)) throw std::runtime_error("Zero dynamic absmax: source quantization undefined");
            scales[t] = absmax / 127.f;
            const float mult = 127.f / absmax;
            for (int k = 0; k < hidden; ++k) dst[k] = i8_rn(row[k]*mult);
        } else {
            // Preserve the source's positive minimum-normal initializer.
            float maxval = std::numeric_limits<float>::min();
            float minval = std::numeric_limits<float>::max();
            for (int k = 0; k < hidden; ++k) {
                maxval = std::max(maxval,row[k]); minval = std::min(minval,row[k]);
            }
            const float scale = (maxval-minval)/255.f;
            if (!(scale > 0.f)) throw std::runtime_error("Zero dynamic range: source quantization undefined");
            const int32_t azp = i32_rn(-128.f-minval/scale);
            scales[t] = scale; azps[t] = azp;
            for (int k = 0; k < hidden; ++k)
                dst[k] = i8(static_cast<int64_t>(i32_rn(row[k]/scale))+azp);
        }
    }
}
