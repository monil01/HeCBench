// Optional actual-field observer; never supplies any production input/result.
#pragma once
#include <cstdint>
#include <sstream>
#include <string>

static uint64_t evidence_bytes(const Config &c, size_t state_bytes) {
    bool shrink = !strcmp(c.op,"bgmv_shrink");
    uint64_t in = uint64_t(c.num_tokens)*(shrink ? c.hidden_size : c.lora_rank);
    uint64_t wt = uint64_t(c.num_loras)*c.hidden_size*c.lora_rank;
    uint64_t out = uint64_t(c.num_tokens)*(shrink ? c.lora_rank : c.hidden_size);
    uint64_t frames = 6*(uint64_t(c.repeat)+1);
    uint64_t raw = shrink ? frames*out*4 :
                   (c.add_to_output ? frames : 6)*out*2;
    return 112+4+uint64_t(c.num_tokens)*4+in*4+wt*6+
           (shrink ? in*2 : 0)+out*4+state_bytes+frames*48+raw+24;
}

struct Evidence {
    FILE *file = nullptr;
    uint64_t frames = 0;
    std::vector<half> warmups[6];
    void write(const void *data, size_t bytes) {
        if (file && fwrite(data,1,bytes,file)!=bytes) { perror("evidence write"); exit(2); }
    }
    void begin(const Config &c, const int *indices,
               const std::vector<float> &input, const std::vector<float> &weight,
               const half *input_half, const half *weight_half,
               const std::vector<float> &reference, const std::mt19937 &rng) {
        const char *path = getenv("BGMV_CAPTURE");
        if (!path) return;
        std::ostringstream stream; stream << rng;
        const std::string state = stream.str();
        uint64_t forecast = evidence_bytes(c,state.size());
        if (forecast > 450000000ULL) {
            fprintf(stderr,"capture forecast %llu exceeds per-case safety budget; no capture/work started\n",
                    (unsigned long long)forecast); exit(2);
        }
        file = fopen(path,"wbx");
        if (!file) { perror("evidence exclusive open"); exit(2); }
        const uint64_t h[] = {0x42474d5643415031ULL,1, uint64_t(strcmp(c.op,"bgmv_shrink")!=0),
            uint64_t(c.num_tokens),uint64_t(c.hidden_size),uint64_t(c.lora_rank),uint64_t(c.num_loras),
            uint64_t(c.repeat),uint64_t(c.add_to_output),uint64_t(c.vectorize),
            uint64_t(input.size()),uint64_t(weight.size()),uint64_t(reference.size()),uint64_t(state.size())};
        write(h,sizeof(h)); write(&c.scaling,sizeof(c.scaling));
        write(indices,size_t(c.num_tokens)*sizeof(int));
        write(input.data(),input.size()*sizeof(float));
        write(weight.data(),weight.size()*sizeof(float));
        if (!h[2]) write(input_half,input.size()*sizeof(half));
        write(weight_half,weight.size()*sizeof(half));
        write(reference.data(),reference.size()*sizeof(float));
        write(state.data(),state.size());
        printf("Actual capture forecast: %llu bytes\n",(unsigned long long)forecast);
    }
    void observe_float(const float *output, size_t n, int block, int iteration, bool warmup) {
        if (!file) return;
        uint64_t record[] = {uint64_t(!warmup),uint64_t(block),uint64_t(iteration),0,uint64_t(n),0};
        write(record,sizeof(record)); write(output,n*sizeof(float)); ++frames;
    }
    void observe_half(const half *output, size_t n, int block, int iteration,
                      bool warmup, bool add) {
        if (!file) return;
        const int blocks[] = {32,64,128,256,512,1024};
        int b = 0; while (b<6 && blocks[b]!=block) ++b;
        if (b==6) { fprintf(stderr,"unsupported observer block\n"); exit(2); }
        bool encoded = !warmup && !add;
        bool exact = true;
        if (warmup && !add) warmups[b].assign(output,output+n);
        if (encoded) exact = warmups[b].size()==n && !memcmp(output,warmups[b].data(),n*sizeof(half));
        uint64_t record[] = {uint64_t(!warmup),uint64_t(block),uint64_t(iteration),
                             uint64_t(encoded),uint64_t(n),uint64_t(!exact)};
        write(record,sizeof(record));
        if (!encoded) write(output,n*sizeof(half));
        ++frames;
        if (!exact) { fprintf(stderr,"actual expand whole-output comparison failed\n"); exit(2); }
    }
    void finish(bool native_ok) {
        if (!file) return;
        uint64_t footer[] = {frames,uint64_t(native_ok),0x454e4442474d5631ULL};
        write(footer,sizeof(footer));
        if (fclose(file)) { perror("evidence close"); exit(2); }
        file = nullptr;
        printf("Observed physical calls: %llu (complete actual fields)\n",(unsigned long long)frames);
    }
};
