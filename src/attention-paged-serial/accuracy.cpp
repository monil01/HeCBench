// Independent dense long-double oracle and analytical fixtures.
#define main benchmark_main
#include "main.cpp"
#undef main

// Arithmetic BF16 oracle, independent of the implementation's bit rounding.
static float oracle_bf(long double value) {
    if (!std::isfinite(value) || value == 0) return float(value);
    int exponent;
    const long double absolute = std::fabs(value);
    std::frexp(absolute, &exponent);
    const long double step = std::ldexp(1.0L, std::max(exponent - 8, -133));
    const long double scaled = absolute / step;
    long double integer = std::floor(scaled);
    const long double fraction = scaled - integer;
    if (fraction > 0.5L || (fraction == 0.5L && std::fmod(integer, 2.0L) != 0)) ++integer;
    return float(std::copysign(integer * step, value));
}

static bool conversion_test() {
    for (float value : {0.f, -0.f, 1.f, -1.f, 1.00390625f, 1.01171875f,
                         -1.00390625f, 0.0888671875f, std::ldexp(1.f,-133),
                         std::ldexp(1.f,-134), std::ldexp(3.f,-134)}) {
        if (rounded(value,true) != oracle_bf(value)) return false;
    }
    if (!std::isnan(rounded(std::numeric_limits<float>::quiet_NaN(),true)) ||
        !std::isinf(rounded(INFINITY,true))) return false;
    uint32_t state = 1234;
    if (xorshift(state) != 0x13d2d77fU) return false;
    state = 1234 ^ 1;
    if (xorshift(state) != 0x13d6f75eU) return false;
    if (generated(1234, 0.125f) != -0.125f ||
        generated(size_t(4294967301ULL),0.125f) != -0.125f + 0.25f * (1295991 * 0x1.0p-24f))
        return false;
    std::printf("PASSED BF16 independent midpoint/subnormal/NaN rounding and RNG golden values\n");
    return true;
}

static float raw(const Inputs& a, size_t p) {
    if (!a.bf16) return a.cache32[p];
    // Mathematical decoding avoids the port's bit-cast BF16 accessor.
    const uint16_t bits = a.cache16[p];
    const int sign = bits & 0x8000 ? -1 : 1;
    const int exponent = (bits >> 7) & 255, mantissa = bits & 127;
    if (exponent == 255) return mantissa ? NAN : sign * INFINITY;
    return exponent ? sign * std::ldexp(float(128 + mantissa), exponent - 134)
                    : sign * std::ldexp(float(mantissa), -133);
}

static bool oracle_test(const Inputs& a, bool constant_values) {
    std::vector<float> got(a.query.size()), weights(a.length);
    std::vector<size_t> bases(a.length);
    attention(a, got, weights, bases);
    long double max_error = 0;
    for (int s = 0; s < a.seqs; ++s)
        for (int h = 0; h < a.heads; ++h) {
            const int len = a.lengths[s];
            const size_t qp = (size_t(s) * a.heads + h) * a.dim;
            // Unpack physical pages into ordinary dense K[token,dim] and
            // V[token,dim] using independently expressed layout formulae.
            std::vector<long double> keys(size_t(len) * a.dim), values(keys.size());
            for (int t = 0; t < len; ++t) {
                const int logical_page = t / a.block_size;
                const int offset = t - logical_page * a.block_size;
                const int physical = a.tables[size_t(s)*a.table_stride+logical_page];
                const size_t base = (size_t(a.page_slot[physical]) * a.heads + h) * a.dim * a.block_size;
                for (int d = 0; d < a.dim; ++d) {
                    const int group = d / a.x, lane = d - group * a.x;
                    keys[size_t(t)*a.dim+d] = raw(a,base+size_t(group*a.block_size+offset)*a.x+lane);
                    values[size_t(t)*a.dim+d] = raw(a,base+size_t(d)*a.block_size+offset);
                }
            }
            std::vector<long double> logits(len);
            long double maximum = -INFINITY;
            for (int t = 0; t < len; ++t) {
                long double sum = 0;
                for (int d = 0; d < a.dim; ++d) sum += a.query[qp+d] * keys[size_t(t)*a.dim+d];
                logits[t] = sum * a.scale + (long double)a.slopes[h] * (t-len+1);
                maximum = std::max(maximum,logits[t]);
            }
            long double total = 0;
            for (auto& value : logits) { value = std::exp(value-maximum); total += value; }
            for (auto& value : logits) {
                value /= total + float(1e-6f);
                if (a.bf16) value = oracle_bf(value);
            }
            for (int d = 0; d < a.dim; ++d) {
                long double expected = 0;
                for (int t = 0; t < len; ++t) {
                    long double product = logits[t] * values[size_t(t)*a.dim+d];
                    if (a.bf16) product = oracle_bf(product);
                    expected += product;
                }
                if (a.bf16) expected = oracle_bf(expected);
                const long double error = std::fabs(got[qp+d]-expected);
                max_error = std::max(max_error,error);
                // BF16 threshold admits final one-ULP variation from GPU/
                // scalar FP32 reductions; FP32 check is tighter than source.
                const long double tolerance = a.bf16 ? 1e-3L : 2e-6L;
                if (!std::isfinite(got[qp+d]) || error > tolerance) {
                    std::fprintf(stderr,"Oracle mismatch bf=%d s=%d h=%d d=%d got=%g expected=%Lg\n",
                                 a.bf16,s,h,d,got[qp+d],expected);
                    return false;
                }
                if (constant_values && std::fabs(got[qp+d]-0.125f) > 1e-3L) return false;
            }
        }
    std::printf("PASSED dense oracle BF16=%d dim=%d length=%d max error=%Le\n",
                a.bf16,a.dim,a.length,max_error);
    return true;
}

static Inputs fixture(bool bf, int dim, int block_size, bool constant) {
    Inputs a;
    a.seqs=2; a.heads=2; a.dim=dim; a.length=block_size*2+1; a.blocks=3;
    a.block_size=block_size; a.bf16=bf; a.x=bf?8:4; a.table_stride=3;
    a.scale=1.f/std::sqrt(float(dim)); a.page_size=size_t(2)*dim*block_size;
    a.lengths={a.length,1}; a.tables={2,0,2,1,2,0}; a.page_slot={1,2,0};
    a.slopes={0.125f,-0.0625f}; a.query.resize(size_t(4)*dim);
    for (size_t p=0;p<a.query.size();++p) a.query[p]=bf?oracle_bf((int(p%17)-8)*0.03125L):float((int(p%17)-8)*0.03125L);
    if (bf) a.cache16.resize(a.page_size*3); else a.cache32.resize(a.page_size*3);
    for (size_t p=0;p<a.page_size*3;++p) {
        const float value=constant?0.125f:float((int((p*7+p/11)%37)-18)*0.0078125);
        if (bf) {
            // Test storage uses the encoder, but independently checked
            // arithmetic decoding/rounding is used for expected values.
            a.cache16[p]=bf16_bits(value);
        } else a.cache32[p]=value;
    }
    // Poison entries unused by BOTH layouts for the length-one sequence.
    // Page 1 is not accessed by the longer sequence. Active K token 0 uses
    // only the first x entries of each block_size*x group; active V uses
    // offsets divisible by block_size. Leave both sets finite.
    const size_t base=size_t(a.page_slot[1])*a.page_size;
    for (int h=0;h<2;++h)
        for (int d=0;d<dim;++d)
            for (int t=1;t<block_size;++t) {
                const size_t p=base+size_t(h*dim+d)*block_size+t;
                const size_t local=size_t(d)*block_size+t;
                if (local % (block_size*a.x) < size_t(a.x)) continue;
                if (bf) a.cache16[p]=0x7fc0; else a.cache32[p]=NAN;
            }
    return a;
}

int main(int argc, char** argv) {
    if (!conversion_test()) return 1;
    for (bool bf : {false,true}) {
        const Inputs seeded=initialize(2,3,32,65,7,bf);
        if (seeded.lengths!=std::vector<int>({50,5})) return 1;
        const std::vector<int> expected_tables={3,0,6,6,6,5,6,0,3,3};
        for (size_t p=0;p<seeded.tables.size();++p)
            if (seeded.tables[p]!=expected_tables[p]) return 1;
        if (!oracle_test(seeded,false)) return 1;
        for (int dim : {32,64,80,96,112,120,128,192,256}) {
            Inputs a=initialize(1,2,dim,33,5,bf);
            if (!oracle_test(a,false)) return 1;
        }
        // Non-seeded fixture has reordering, repeated physical pages,
        // partial final pages, both ALiBi signs and unused NaN cache entries.
        Inputs a=fixture(bf,32,bf?32:16,false);
        if (!oracle_test(a,false)) return 1;
        Inputs constant=initialize(1,1,32,1,1,bf);
        if (bf) std::fill(constant.cache16.begin(),constant.cache16.end(),bf16_bits(0.125f));
        else std::fill(constant.cache32.begin(),constant.cache32.end(),0.125f);
        if (!oracle_test(constant,true)) return 1;
    }
    if (argc > 1) {
        const int blocks=std::atoi(argv[1]);
        if (blocks<=0) return 1;
        for (bool bf : {false,true})
            if (!oracle_test(initialize(8,32,128,4096,blocks,bf),false)) return 1;
    }
    std::printf("PASS independent packed-layout, BF16 products, ALiBi, variable lengths and block aliasing checks\n");
}
