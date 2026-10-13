#define main quantVLLM_benchmark_main
#include "main.cpp"
#undef main

static bool literal_mode(int mode, const std::vector<float>& input, const std::vector<int>& expected,
                         float expected_scale, int expected_azp) {
    std::vector<int8_t> out(input.size(),-99);
    float scale = -99; int32_t azp = -99;
    compute(mode,input.data(),out.data(),1,input.size(),&scale,&azp);
    for (size_t i = 0; i < out.size(); ++i) if (out[i] != expected[i]) return false;
    if (mode >= 2 && scale != expected_scale) return false;
    if (mode == 3 && azp != expected_azp) return false;
    return verify(mode,input.data(),out.data(),1,input.size(),&scale,&azp);
}

int main() {
    std::fesetround(FE_TONEAREST);
    const float values[] = {-2.5f,-1.5f,-0.5f,0.5f,1.5f,2.5f,127.5f,-128.5f,10000.f};
    const int rounded[] = {-2,-2,0,0,2,2,127,-128,127};
    for (int i = 0; i < 9; ++i) if (i8_rn(values[i]) != rounded[i]) return 1;
    if (i32_rn(2147483648.f) != INT32_MAX || i32_rn(-2147483648.f) != INT32_MIN) return 1;
    if (!literal_mode(0,{-100.f,-0.25f,-0.15f,-0.05f,0.05f,0.15f,0.25f,100.f},
                         {-128,-2,-2,0,0,2,2,127},0,0)) return 1;
    if (!literal_mode(1,{-100.f,-0.25f,-0.15f,-0.05f,0.05f,0.15f,0.25f,100.f},
                         {-128,52,52,54,54,56,56,127},0,0)) return 1;
    if (!literal_mode(2,{-127.f,-2.5f,-1.5f,-0.5f,0.5f,1.5f,2.5f,127.f},
                         {-127,-2,-2,0,0,2,2,127},1,0)) return 1;
    if (!literal_mode(3,{-128.f,-2.5f,-1.5f,-0.5f,0.5f,1.5f,2.5f,127.f},
                         {-128,-2,-2,0,0,2,2,127},1,0)) return 1;
    if (!literal_mode(3,{-64.f,-32.f,0.f,191.f},{-128,-96,-64,127},1,-64)) return 1;
    // Preserve FLT_MIN max initializer: an all-negative row includes zero as
    // the effective upper endpoint instead of using the actual negative max.
    if (!literal_mode(3,{-255.f,-128.f,-1.f},{-128,-1,126},1,127)) return 1;
    if (fp16_bits(1.f) != 0x3c00 || fp16_bits(-2.f) != 0xc000 ||
        fp16_bits(65504.f) != 0x7bff || fp16_bits(std::ldexp(1.f,-24)) != 1 ||
        fp16_bits(std::ldexp(1.f,-25)) != 0 ||
        fp16_bits(3*std::ldexp(1.f,-25)) != 2) return 1;
    // Verify every finite binary16 encoding independently with arithmetic decode.
    for (uint32_t h = 0; h < 65536; ++h) {
        const int e = (h>>10)&31, f = h&1023;
        if (e == 31) continue;
        const double x = e ? std::ldexp(1.0+f/1024.0,e-15) : std::ldexp(static_cast<double>(f),-24);
        const float expected = static_cast<float>(h&0x8000 ? -x : x);
        if (bits(fp16_float(h)) != bits(expected) || fp16_bits(expected) != h) return 1;
    }
    const int bf_inputs[] = {513,515,699,698,-299,301,303};
    const int bf_expected[] = {512,516,700,696,-300,300,304};
    for (int i = 0; i < 7; ++i) if (input_round(bf_inputs[i],1) != bf_expected[i]) return 1;
    // Independent arithmetic quantization to precision grids for every possible
    // standard RNG integer, rather than trusting bit-conversion round trips.
    for (int x = -300; x <= 699; ++x) {
        if (input_round(x,0) != x || input_round(x,2) != x) return 1;
        int exponent = 0;
        std::frexp(std::abs(static_cast<double>(x)),&exponent);
        const double step = std::ldexp(1.0,exponent-8);
        const float units = static_cast<float>(x/step);
        const float expected = static_cast<float>(oracle_integer(units)*step);
        if (input_round(x,1) != expected) return 1;
    }
    int cases = 0;
    for (int hidden : {3,33,1023,1024,1025,5137}) for (int kind = 0; kind < 3; ++kind) {
        const int tokens = 3;
        std::vector<float> input(tokens*hidden), scales(tokens);
        std::vector<int8_t> out(input.size()); std::vector<int32_t> azps(tokens);
        std::srand(123);
        for (float& x : input) x = input_round(std::rand()%1000-300,kind);
        for (int mode = 0; mode < 4; ++mode) {
            compute(mode,input.data(),out.data(),tokens,hidden,scales.data(),azps.data());
            if (!verify(mode,input.data(),out.data(),tokens,hidden,scales.data(),azps.data())) return 1;
            ++cases;
            out[0] = out[0] == 127 ? -128 : 127;
            if (verify(mode,input.data(),out.data(),tokens,hidden,scales.data(),azps.data())) return 1;
        }
    }
    bool rejected = false;
    try { float zero = 0, scale; int8_t out; int32_t azp; compute(2,&zero,&out,1,1,&scale,&azp); }
    catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) return 1;
    std::printf("PASS: literal quantizers/ties/saturation, all finite FP16 encodings, BF16 RNG grid, %d independent boundary cases, corruption/undefined-row rejection\n",cases);
    return 0;
}
