// Original source oracle plus independent MT/distribution/binary16/dot math.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <cfenv>
#include <cfloat>
#include <stdexcept>
#include <limits>

static uint64_t checks=0, actual_fields=0, quant_fields=0, rng_fields=0;
static long double max_quant_error=0, max_ideal_error=0, max_ratio=0;
static void require(bool ok,const char *what) {
    ++checks; if(!ok) throw std::runtime_error(what);
}
static bool equal_float(float a,float b) {return !memcmp(&a,&b,4);}
static uint16_t bits(half h) {uint16_t u;memcpy(&u,&h,2);return u;}
static half from_bits(uint16_t u) {half h;memcpy(&h,&u,2);return h;}

// Mathematical binary16 decoding and round-nearest/even encoding; no _Float16
// arithmetic/casts in these independent routines.
static long double decode(uint16_t u) {
    int e=(u>>10)&31,m=u&1023;
    long double a=e==31 ? (m ? std::numeric_limits<long double>::quiet_NaN() :
                                    std::numeric_limits<long double>::infinity()) :
                  (e ? ldexpl(1024+m,e-25) : ldexpl(m,-24));
    return u&0x8000 ? -a : a;
}
static uint16_t round_half(long double x) {
    uint16_t sign=std::signbit(x)?0x8000:0;
    long double a=fabsl(x);
    if(std::isnan(a)) return sign|0x7e00;
    if(a>=65520 || std::isinf(a)) return sign|0x7c00;
    if(a==0) return sign;
    int exponent=ilogbl(a);
    int shift=exponent < -14 ? -24 : exponent-10;
    long double units=ldexpl(a,-shift), lower=floorl(units), fraction=units-lower;
    unsigned n=(unsigned)lower;
    if(fraction>0.5L || (fraction==0.5L && (n&1))) ++n;
    if(exponent < -14) return sign|n;
    if(n==2048) {n=1024;++exponent;}
    return sign|uint16_t(((exponent+15)<<10)+(n-1024));
}

// Independently implemented 32-bit MT19937 recurrence, seed and tempering.
struct MathMT {
    uint32_t state[624]; int position=624;
    explicit MathMT(uint32_t seed) {
        state[0]=seed;
        for(uint32_t i=1;i<624;++i) state[i]=1812433253U*(state[i-1]^(state[i-1]>>30))+i;
    }
    uint32_t next() {
        if(position==624) {
            for(int i=0;i<624;++i) {
                uint32_t v=(state[i]&0x80000000U)|(state[(i+1)%624]&0x7fffffffU);
                state[i]=state[(i+397)%624]^(v>>1)^((v&1)?0x9908b0dfU:0U);
            }
            position=0;
        }
        uint32_t v=state[position++];
        v^=v>>11;v^=(v<<7)&0x9d2c5680U;v^=(v<<15)&0xefc60000U;v^=v>>18;return v;
    }
    int index(unsigned n) {
        uint64_t product=uint64_t(next())*n; uint32_t low=uint32_t(product);
        if(low<n) {uint32_t threshold=uint32_t(-n)%n;
            while(low<threshold) {product=uint64_t(next())*n;low=uint32_t(product);}}
        return int(product>>32);
    }
    float uniform() {
        // GCC13 generate_canonical<float,24>: one rounded u32 -> FP32 /2^32,
        // clamp to nextafter(1,0), then source FP32 multiply2 and subtract1.
        float u=float(next()); u=u/4294967296.0f;
        if(u>=1.0f) u=std::nextafter(1.0f,0.0f);
        float scaled=u*2.0f;return scaled-1.0f;
    }
};

struct Fields {
    Config c{}; bool shrink=false;
    std::vector<int> indices;
    std::vector<float> input,weight,reference;
    std::vector<half> input_h,weight_h;
    std::string state;
};
static Fields generated(bool shrink,int tokens,bool vectorize) {
    Fields f;f.shrink=shrink;
    strcpy(f.c.op,shrink?"bgmv_shrink":"bgmv_expand");
    f.c.num_tokens=tokens;f.c.hidden_size=4096;f.c.lora_rank=16;f.c.num_loras=4;
    f.c.repeat=200;f.c.vectorize=vectorize;f.c.scaling=1;f.c.add_to_output=false;
    std::mt19937 rng(19937);std::uniform_int_distribution<int> ids(0,3);
    std::uniform_real_distribution<float> dist(-1,1);
    f.indices.resize(tokens);for(int &i:f.indices)i=ids(rng);
    f.input.resize(size_t(tokens)*(shrink?4096:16));f.weight.resize(4*4096*16);
    for(float &x:f.input)x=dist(rng);
    for(float &x:f.weight)x=dist(rng);
    if(shrink) {f.input_h.resize(f.input.size());
        for(size_t i=0;i<f.input.size();++i)f.input_h[i]=half(f.input[i]);}
    f.weight_h.resize(f.weight.size());
    for(size_t i=0;i<f.weight.size();++i)f.weight_h[i]=half(f.weight[i]);
    f.reference.resize(size_t(tokens)*(shrink?16:4096),0.f);
    if(shrink)ref_bgmv_shrink_cpu(f.reference.data(),f.input.data(),f.weight.data(),f.indices.data(),tokens,4096,16,1);
    else ref_bgmv_expand_cpu(f.reference.data(),f.input.data(),f.weight.data(),f.indices.data(),tokens,4096,16,false);
    std::ostringstream stream;stream<<rng;f.state=stream.str();return f;
}
static void check_rng_half_oracle(const Fields &f) {
    MathMT math(19937);
    for(int i:f.indices) {require(i==math.index(f.c.num_loras),"all actual adapter RNG indices");++rng_fields;}
    for(float x:f.input) {require(equal_float(x,math.uniform()),"all actual input RNG floats");++rng_fields;}
    for(float x:f.weight) {require(equal_float(x,math.uniform()),"all actual weights/unused RNG floats");++rng_fields;}
    std::istringstream stream(f.state);
    for(int i=0;i<624;++i) {uint64_t actual;require(bool(stream>>actual) && actual==math.state[i],"complete actual MT state");}
    int position;require(bool(stream>>position)&&position==math.position,"actual MT position");
    std::string extra;require(!(stream>>extra),"MT state exact end");
    if(f.shrink)for(size_t i=0;i<f.input.size();++i)
        require(bits(f.input_h[i])==round_half(f.input[i]),"actual input independent half rounding");
    for(size_t i=0;i<f.weight.size();++i)
        require(bits(f.weight_h[i])==round_half(f.weight[i]),"actual weights independent half rounding");
    std::vector<float> reference(f.reference.size(),0.f);
    if(f.shrink)ref_bgmv_shrink_cpu(reference.data(),f.input.data(),f.weight.data(),f.indices.data(),
                                  f.c.num_tokens,f.c.hidden_size,f.c.lora_rank,f.c.scaling);
    else ref_bgmv_expand_cpu(reference.data(),f.input.data(),f.weight.data(),f.indices.data(),
                            f.c.num_tokens,f.c.hidden_size,f.c.lora_rank,f.c.add_to_output);
    for(size_t i=0;i<reference.size();++i)
        require(equal_float(reference[i],f.reference[i]),"actual original unquantized FP32 oracle exact replay");
}

// Separate literal source-CPU worker partials, publication and canonical FP32
// reduction replay; does NOT call production kernels or production launchers.
static float source_dot(const Fields &f,size_t out,int block) {
    int width=f.shrink?f.c.hidden_size:f.c.lora_rank;
    int columns=f.shrink?f.c.lora_rank:f.c.hidden_size;
    int token=int(out/columns),column=int(out%columns),id=f.indices[token];
    size_t wi=(size_t(id)*columns+column)*width,ii=size_t(token)*width;
    float slots[1024];
    int q=width/block,r=width%block,cursor=0;
    for(int lane=0;lane<block;++lane) {
        float sum=0;int count=q+(lane<r);
        for(int k=cursor;k<cursor+count;++k) {
            float a=f.shrink?float(f.input_h[ii+k]):f.input[ii+k];
            float b=float(f.weight_h[wi+k]);sum+=a*b;
        }
        slots[lane]=sum;cursor+=count;
    }
    for(int span=2;span<=block;span*=2)
        for(int first=0;first<block;first+=span)slots[first]=slots[first]+slots[first+span/2];
    return slots[0];
}
struct MathDots {
    std::vector<long double> quant,ideal,absolute;
    explicit MathDots(const Fields &f) {
        size_t n=f.reference.size();quant.resize(n);ideal.resize(n);absolute.resize(n);
        int width=f.shrink?f.c.hidden_size:f.c.lora_rank;
        int columns=f.shrink?f.c.lora_rank:f.c.hidden_size;
        for(size_t out=0;out<n;++out) {
            int t=int(out/columns),col=int(out%columns),id=f.indices[t];
            size_t wi=(size_t(id)*columns+col)*width,ii=size_t(t)*width;
            long double s=0,exact=0,ab=0;
            for(int k=0;k<width;++k) {
                long double a=f.shrink?decode(bits(f.input_h[ii+k])):f.input[ii+k];
                long double b=decode(bits(f.weight_h[wi+k]));
                s+=a*b;ab+=fabsl(a*b);
                exact+=(long double)f.input[ii+k]*(long double)f.weight[wi+k];
            }
            quant[out]=s;ideal[out]=exact;absolute[out]=ab;
        }
    }
};
static long double gamma_n(unsigned n) {long double v=n*ldexpl(1.L,-24);return v/(1-v);}
static long double dot_bound(const Fields &f,const MathDots &m,size_t i,int block) {
    unsigned width=f.shrink?f.c.hidden_size:f.c.lora_rank,log=0;
    for(int b=block;b>1;b/=2)++log;
    long double ld_round=(width+2)*LDBL_EPSILON;
    return (gamma_n((width+block-1)/block+log+2)+ld_round/(1-ld_round))*m.absolute[i]+LDBL_MIN;
}
static void check_math(const Fields &f,const MathDots &m,size_t i,int block,int repetition,
                       long double actual) {
    long double e=dot_bound(f,m,i,block),expected,bound,ideal;
    if(f.shrink) {
        long double scale=f.c.scaling;
        expected=repetition*scale*m.quant[i];ideal=repetition*scale*m.ideal[i];
        bound=repetition*fabsl(scale)*e+
            gamma_n(repetition+2)*repetition*fabsl(scale)*(fabsl(m.quant[i])+e);
    } else {
        // Full original expand is overwrite. Add recurrence is tested separately.
        require(!f.c.add_to_output,"full independent overwrite model domain");
        expected=m.quant[i];ideal=m.ideal[i];
        bound=e+ldexpl(1.L,-11)*(fabsl(expected)+e)+ldexpl(1.L,-25);
    }
    long double error=fabsl(actual-expected);
    require(std::isfinite(actual) && error<=bound,"independent quantized-dot IEEE arithmetic bound");
    long double ideal_budget=bound+fabsl(expected-ideal)+
        8*LDBL_EPSILON*(fabsl(expected)+fabsl(ideal)+fabsl(actual));
    require(fabsl(actual-ideal)<=ideal_budget,"independent ideal LD operator/quantization budget");
    max_quant_error=std::max(max_quant_error,error);
    max_ideal_error=std::max(max_ideal_error,fabsl(actual-ideal));
    if(bound>0)max_ratio=std::max(max_ratio,error/bound);
    ++quant_fields;
}

static void half_fixtures() {
    require(fegetround()==FE_TONEAREST,"source nearest-even rounding context");
    for(unsigned u=0;u<65536;++u) {
        float actual=float(from_bits(uint16_t(u)));long double expected=decode(uint16_t(u));
        require((std::isnan(actual)&&std::isnan(expected)) ||
                (actual==expected && std::signbit(actual)==std::signbit(expected)),"all binary16 decode/class/sign");
        if(std::isfinite(expected)) require(bits(half(actual))==u,"all finite half exact roundtrip");
    }
    // Every positive finite adjacent midpoint and its two FP32 neighbors,
    // both signs: exact mathematical ties-to-even, including subnormal boundary.
    for(unsigned u=0;u<0x7bff;++u) {
        float midpoint=float((decode(uint16_t(u))+decode(uint16_t(u+1)))/2);
        float samples[]={std::nextafter(midpoint,-INFINITY),midpoint,std::nextafter(midpoint,INFINITY)};
        for(float sample:samples)for(int sign:{1,-1}) {
            float x=sample*sign;
            require(bits(half(x))==round_half(x),"all half midpoint/neighbor/sign rounding");
        }
    }
    for(float x:{0.f,-0.f,65504.f,65519.f,65520.f,-65520.f,INFINITY,-INFINITY})
        require(bits(half(x))==round_half(x),"half zero/overflow/infinity boundary");
}
static void fixtures() {
    half_fixtures();
    const int blocks[]={32,64,128,256,512,1024};
    // Exact controlled adapter/operator cases, odd widths and nonzero prev;
    // products/sums are binary rationals, independent answers are exact.
    const int ids[]={0,1};
    half a[]={half(1),half(-2),half(.5),half(3),half(-1),half(-1),half(2),half(1),half(0),half(4)};
    half w[2*3*5];for(int id=0;id<2;++id)for(int r=0;r<3;++r)for(int k=0;k<5;++k)
        w[(id*3+r)*5+k]=half((id+1)*(r+1)*(k==r?1.f:0.f));
    for(int b:blocks)for(bool vectorize:{false,true}) {
        float out[8];for(float &v:out)v=-.25f;
        for(int rep=1;rep<=5;++rep) {
            launch_bgmv_shrink(out+1,a,w,ids,2,5,3,-.5f,vectorize,b);
            require(out[0]==-.25f && out[7]==-.25f,"shrink guards");
            for(int t=0;t<2;++t)for(int r=0;r<3;++r) {
                long double dot=decode(bits(a[t*5+r]))*(t+1)*(r+1);
                require(out[1+t*3+r]==-.25L-.5L*rep*dot,"known odd-width shrink/scale/adapter/add math");
            }
        }
    }
    float in[]={1.f,-2.f,.5f,-1.f,2.f,1.f};half weights[2*5*3];
    for(int id=0;id<2;++id)for(int col=0;col<5;++col)for(int k=0;k<3;++k)
        weights[(id*5+col)*3+k]=half((id+1)*(col+1)*(k==col%3?.25f:0.f));
    for(int b:blocks)for(bool add:{false,true}) {
        half out[12];for(half &v:out)v=half(-.25f);
        for(int rep=1;rep<=200;++rep) {
            launch_bgmv_expand(out+1,in,weights,ids,2,5,3,add,b);
            require(out[0]==half(-.25f)&&out[11]==half(-.25f),"expand guards");
            for(int t=0;t<2;++t)for(int col=0;col<5;++col) {
                long double dot=(long double)in[t*3+col%3]*(t+1)*(col+1)*.25L;
                long double expected=add?-.25L+rep*dot:dot;
                require(bits(out[1+t*5+col])==round_half(expected),"known expand/add 200 physical recurrences");
            }
        }
    }
    // Zero operator, including signed inputs and unused adapter allocations.
    for(half &v:weights)v=half(0);
    half zero[10]={};launch_bgmv_expand(zero,in,weights,ids,2,5,3,false,1024);
    for(half v:zero)require(float(v)==0,"zero operator");
    MathMT known(5489);require(known.next()==3499211612U,"published MT19937 seed5489 first word");
    // Non-dyadic input fixtures exercise the independent quantized/ideal models
    // and separate source replay before the once-only full native capture.
    for(bool shrink:{false,true}) {
        Fields f;f.shrink=shrink;strcpy(f.c.op,shrink?"bgmv_shrink":"bgmv_expand");
        f.c.num_tokens=3;f.c.hidden_size=17;f.c.lora_rank=5;f.c.num_loras=3;
        f.c.repeat=200;f.c.scaling=.7f;
        std::mt19937 rng(19937);std::uniform_int_distribution<int> ids_dist(0,2);
        std::uniform_real_distribution<float> dist(-1,1);
        f.indices.resize(3);for(int &id:f.indices)id=ids_dist(rng);
        f.input.resize(3*(shrink?17:5));f.weight.resize(3*17*5);
        for(float &v:f.input)v=dist(rng);
        for(float &v:f.weight)v=dist(rng);
        if(shrink) {f.input_h.resize(f.input.size());
            for(size_t i=0;i<f.input.size();++i)f.input_h[i]=half(f.input[i]);}
        f.weight_h.resize(f.weight.size());
        for(size_t i=0;i<f.weight.size();++i)f.weight_h[i]=half(f.weight[i]);
        f.reference.assign(3*(shrink?5:17),0.f);
        if(shrink)ref_bgmv_shrink_cpu(f.reference.data(),f.input.data(),f.weight.data(),f.indices.data(),3,17,5,.7f);
        else ref_bgmv_expand_cpu(f.reference.data(),f.input.data(),f.weight.data(),f.indices.data(),3,17,5,false);
        std::ostringstream state_stream;state_stream<<rng;f.state=state_stream.str();
        check_rng_half_oracle(f);MathDots math(f);
        for(int block:blocks) {
            size_t n=f.reference.size();std::vector<float> src(n),out(n,0.f),expected(n,0.f);
            std::vector<half> out_h(n,half(0));
            for(size_t i=0;i<n;++i)src[i]=source_dot(f,i,block);
            for(int rep=1;rep<=200;++rep) {
                if(shrink)launch_bgmv_shrink(out.data(),f.input_h.data(),f.weight_h.data(),f.indices.data(),3,17,5,.7f,true,block);
                else launch_bgmv_expand(out_h.data(),f.input.data(),f.weight_h.data(),f.indices.data(),3,17,5,false,block);
                for(size_t i=0;i<n;++i) {
                    if(shrink) {expected[i]+=.7f*src[i];
                        require(equal_float(out[i],expected[i]),"fractional sourceCPU shrink all200states");
                        check_math(f,math,i,block,rep,out[i]);
                    } else {
                        require(bits(out_h[i])==round_half(src[i]),"fractional sourceCPU/half expand");
                        check_math(f,math,i,block,1,decode(bits(out_h[i])));
                    }
                }
            }
        }
    }
    printf("fixtures PASS checks=%llu exhaustive_half_patterns=65536 midpoint_sign_neighbor_cases=190458 add_repetitions=200\n",
           (unsigned long long)checks);
}

static void preflight() {
    uint64_t forecast=0;
    for(int which=0;which<6;++which) {
        bool shrink=which<4,vec=shrink && (which&1);
        int tokens=(which==2||which==3||which==5)?512:1;
        Fields f=generated(shrink,tokens,vec);check_rng_half_oracle(f);
        uint64_t bytes=evidence_bytes(f.c,f.state.size());forecast+=bytes;
        printf("forecast case=%d op=%s T=%d vectorize=%d exact_bytes=%llu state_bytes=%zu\n",
               which,f.c.op,tokens,vec,(unsigned long long)bytes,f.state.size());fflush(stdout);
        const int blocks[]={32,64,128,256,512,1024};
        for(int block:blocks) {
            float maxerr=0;
            if(shrink) {
                std::vector<float> out(f.reference.size(),0.f);
                launch_bgmv_shrink(out.data(),f.input_h.data(),f.weight_h.data(),f.indices.data(),
                                   tokens,4096,16,1,vec,block);
                for(size_t i=0;i<out.size();++i) {
                    require(std::isfinite(out[i]),"preflight finite shrink");
                    maxerr=fmaxf(maxerr,fabsf(out[i]-f.reference[i]));
                }
            } else {
                std::vector<half> out(f.reference.size(),half(0));
                launch_bgmv_expand(out.data(),f.input.data(),f.weight_h.data(),f.indices.data(),tokens,4096,16,false,block);
                for(size_t i=0;i<out.size();++i) {
                    require(std::isfinite(float(out[i])),"preflight finite expand");
                    maxerr=fmaxf(maxerr,fabsf(float(out[i])-f.reference[i]));
                }
            }
            printf("original_warmup_preflight case=%d block=%d full_fields=%zu max_err=%.9g native_threshold=0.1 %s\n",
                   which,block,f.reference.size(),maxerr,maxerr<.1f?"PASS":"FAIL");fflush(stdout);
            require(maxerr<.1f,"original full-shape warmup source tolerance failure; DO NOT RUN FULLNATIVE");
        }
    }
    require(forecast<450000000ULL,"complete six-case actual forecast budget");
    printf("preflight PASS exact_six_capture_bytes=%llu owned_budget=500000000 no_timed_standard_run checks=%llu\n",
           (unsigned long long)forecast,(unsigned long long)checks);
}

static void read_exact(FILE *f,void *p,size_t n) {require(fread(p,1,n,f)==n,"capture truncated");}
static void validate(const char *path, bool standard) {
    FILE *file=fopen(path,"rb");require(file,"capture open");uint64_t h[14];read_exact(file,h,sizeof(h));
    require(h[0]==0x42474d5643415031ULL && h[1]==1 && h[2]<=1,"capture magic/version/op");
    require(h[3]>0&&h[4]>0&&h[5]>0&&h[6]>0&&h[7]>0&&h[7]<=INT_MAX&&h[8]==0&&h[9]<=1&&
            h[4]<=INT_MAX&&h[5]<=INT_MAX&&h[6]<=INT_MAX&&h[3]<=uint64_t(INT_MAX)/h[4]&&
            h[3]<=uint64_t(INT_MAX)/h[5]&&h[4]<=uint64_t(INT_MAX)/h[5]&&
            h[6]<=uint64_t(INT_MAX)/(h[4]*h[5]), "safe source dimensions/reps/overwrite");
    if(standard) require((h[3]==1||h[3]==512)&&h[4]==4096&&h[5]==16&&h[6]==4&&h[7]==200,
                         "full original shape/precision/reps");
    Fields f;f.shrink=!h[2];strcpy(f.c.op,f.shrink?"bgmv_shrink":"bgmv_expand");
    f.c.num_tokens=int(h[3]);f.c.hidden_size=int(h[4]);f.c.lora_rank=int(h[5]);f.c.num_loras=int(h[6]);
    f.c.repeat=int(h[7]);f.c.add_to_output=bool(h[8]);f.c.vectorize=bool(h[9]);
    read_exact(file,&f.c.scaling,4);require(f.c.scaling==1,"full original scaling");
    require(h[10]==h[3]*(f.shrink?h[4]:h[5])&&h[11]==h[6]*h[4]*h[5]&&
            h[12]==h[3]*(f.shrink?h[5]:h[4])&&h[13]<20000,"capture field lengths");
    f.indices.resize(h[3]);f.input.resize(h[10]);f.weight.resize(h[11]);f.reference.resize(h[12]);
    if(f.shrink)f.input_h.resize(h[10]);
    f.weight_h.resize(h[11]);f.state.resize(h[13]);
    read_exact(file,f.indices.data(),f.indices.size()*4);read_exact(file,f.input.data(),f.input.size()*4);
    read_exact(file,f.weight.data(),f.weight.size()*4);
    if(f.shrink)read_exact(file,f.input_h.data(),f.input_h.size()*2);
    read_exact(file,f.weight_h.data(),f.weight_h.size()*2);read_exact(file,f.reference.data(),f.reference.size()*4);
    read_exact(file,f.state.data(),f.state.size());check_rng_half_oracle(f);
    MathDots math(f);std::vector<float> source[6],state[6];std::vector<half> canonical[6];
    const int blocks[]={32,64,128,256,512,1024};size_t n=f.reference.size();
    for(int b=0;b<6;++b) {source[b].resize(n);state[b].assign(n,0.f);
        for(size_t i=0;i<n;++i)source[b][i]=source_dot(f,i,blocks[b]);}
    uint64_t frame_count=0;
    for(int phase=0;phase<2;++phase) for(int b=0;b<6;++b) {
        int reps=phase?f.c.repeat:1;
        for(int rep=0;rep<reps;++rep) {
            uint64_t record[6];read_exact(file,record,sizeof(record));++frame_count;
            bool encoded=!f.shrink&&phase;
            require(record[0]==uint64_t(phase)&&record[1]==uint64_t(blocks[b])&&record[2]==uint64_t(rep)&&
                    record[3]==uint64_t(encoded)&&record[4]==n&&record[5]==0,"all actual frame ownership/count/bitcompare");
            if(f.shrink) {
                std::vector<float> actual(n);read_exact(file,actual.data(),n*4);
                for(size_t i=0;i<n;++i) {
                    float increment=f.c.scaling*source[b][i];
                    float expected=phase ? state[b][i]+increment : 0.f+increment;
                    if(phase)state[b][i]=expected;
                    require(equal_float(actual[i],expected),"actual shrink every-state canonical sourceCPU bits");
                    if(!phase)require(fabsf(actual[i]-f.reference[i])<.1f,"actual native threshold unchanged");
                    check_math(f,math,i,blocks[b],phase?rep+1:1,actual[i]);++actual_fields;
                }
            } else {
                if(!encoded) {canonical[b].resize(n);read_exact(file,canonical[b].data(),n*2);}
                for(size_t i=0;i<n;++i) {
                    half actual=canonical[b][i];
                    require(bits(actual)==round_half(source[b][i]),"actual expand sourceCPU/independent half bits");
                    if(!phase)require(fabsf(float(actual)-f.reference[i])<.1f,"actual expand native threshold unchanged");
                    check_math(f,math,i,blocks[b],1,decode(bits(actual)));++actual_fields;
                }
            }
        }
    }
    uint64_t footer[3];read_exact(file,footer,sizeof(footer));
    require(footer[0]==6*(h[7]+1)&&footer[0]==frame_count&&footer[1]==1&&footer[2]==0x454e4442474d5631ULL&&fgetc(file)==EOF,
            "all physical calls/native footer/exact EOF");fclose(file);
    printf("%s_accuracy PASS file=%s physical_calls=%llu actual_fields=%llu source_quantized_bits=exact "
           "original_FP32_oracle_bits=exact RNG_fields=%llu quantized_math_fields=%llu checks=%llu "
           "max_quantized_error=%.12Lg max_ideal_error=%.12Lg max_IEEE_bound_ratio=%.9Lg "
           "native_warmup_threshold=0.1 no_measured_GPU\n",standard?"full":"reduced",path,(unsigned long long)frame_count,
           (unsigned long long)actual_fields,(unsigned long long)rng_fields,(unsigned long long)quant_fields,
           (unsigned long long)checks,max_quant_error,max_ideal_error,max_ratio);
}
int main(int argc,char **argv) {
    try {
        require(fegetround()==FE_TONEAREST,"source FE_TONEAREST context");
        if(argc==2&&!strcmp(argv[1],"--fixtures"))fixtures();
        else if(argc==2&&!strcmp(argv[1],"--preflight"))preflight();
        else if(argc==3&&!strcmp(argv[1],"--validate"))validate(argv[2],true);
        else if(argc==3&&!strcmp(argv[1],"--validate-reduced"))validate(argv[2],false);
        else {fprintf(stderr,"Usage: %s --fixtures | --preflight | --validate ACTUAL_CAPTURE | --validate-reduced ACTUAL_CAPTURE\n",argv[0]);return 1;}
        return 0;
    } catch(const std::exception &e) {
        fprintf(stderr,"accuracy FAIL %s checks=%llu\n",e.what(),(unsigned long long)checks);return 3;
    }
}
