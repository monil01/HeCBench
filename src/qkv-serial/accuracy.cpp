// Analytical checks on exact dyadic inputs, independent of forward's layout.
#define main qkv_benchmark_main
#include "main.cpp"
#undef main

int main() {
    const size_t BT = 130;
    const int C = 65, OC = 137;
    std::vector<float> inp(BT*C), weight(OC*C), wt(OC*C), bias(OC), out(BT*OC);
    for (size_t i = 0; i < inp.size(); ++i) inp[i] = (static_cast<int>(i%17)-8)/16.f;
    for (size_t i = 0; i < weight.size(); ++i) weight[i] = (static_cast<int>(i%23)-11)/32.f;
    for (int o = 0; o < OC; ++o) bias[o] = (o%7-3)/8.f;
    for (int o = 0; o < OC; ++o)
        for (int k = 0; k < C; ++k) wt[static_cast<size_t>(k)*OC+o] = weight[o*C+k];
    for (int kernel = 1; kernel <= 4; ++kernel) {
        for (int has_bias = 0; has_bias < 2; ++has_bias) {
            forward(kernel, out.data(), inp.data(), wt.data(), has_bias ? bias.data() : nullptr, BT, C, OC);
            for (size_t row = 0; row < BT; ++row) {
                for (int o = 0; o < OC; ++o) {
                    // Products and sums fit exactly in float32 for these inputs.
                    double expected = has_bias ? bias[o] : 0;
                    for (int k = 0; k < C; ++k)
                        expected += static_cast<double>(inp[row*C+k])*weight[o*C+k];
                    if (out[row*OC+o] != expected) {
                        std::fprintf(stderr,"Analytical FAIL: kernel=%d bias=%d row=%zu col=%d\n",kernel,has_bias,row,o);
                        return 1;
                    }
                }
            }
        }
        // dy[row,o]/dweight[o,k] = inp[row,k]; central difference is exact here.
        const int o = 136, k = 64;
        const float old = wt[k*OC+o], h = 0.125f;
        wt[k*OC+o] = old+h;
        forward(kernel, out.data(), inp.data(), wt.data(), bias.data(), BT, C, OC);
        std::vector<float> plus = out;
        wt[k*OC+o] = old-h;
        forward(kernel, out.data(), inp.data(), wt.data(), bias.data(), BT, C, OC);
        wt[k*OC+o] = old;
        for (size_t row = 0; row < BT; ++row)
            if ((plus[row*OC+o]-out[row*OC+o])/(2*h) != inp[row*C+k]) {
                std::fprintf(stderr,"Derivative FAIL: kernel=%d row=%zu\n",kernel,row);
                return 1;
            }
    }
    // Non-dyadic random data: independent scalar CUDA kernel4 index/order check.
    std::srand(0);
    random_fill(inp); random_fill(weight); random_fill(bias);
    for (int o = 0; o < OC; ++o)
        for (int k = 0; k < C; ++k) wt[static_cast<size_t>(k)*OC+o] = weight[o*C+k];
    forward(4, out.data(), inp.data(), wt.data(), bias.data(), BT, C, OC);
    for (size_t row = 0; row < BT; ++row)
        for (int o = 0; o < OC; ++o) {
            const int tx = (row%128)/8, ty = (o%128)/8;
            float expected = bias[o];
            for (int so = 0; so < C; so += 32) {
                const int n = std::min(32, C-so);
                const int start = (4*(16*ty+tx))%32;
                for (int s = start; s < start+n; ++s) {
                    const int k = so + s%n;
                    expected = std::fma(inp[row*C+k],weight[o*C+k],expected);
                }
            }
            if (out[row*OC+o] != expected) {
                std::fprintf(stderr,"Rotation FAIL: row=%zu col=%d\n",row,o);
                return 1;
            }
        }
    std::puts("PASS: all kernels, exact analytical outputs with/without bias, derivatives, kernel4 order");
    return 0;
}
