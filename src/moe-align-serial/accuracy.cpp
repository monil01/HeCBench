#define main moe_align_benchmark_main
#include "main.cpp"
#undef main

int main() {
    // Literal analytical fixture: three assignments per expert, padded to four.
    const int ids[] = {2,3,0,1,2,0,1,3,0,1,2,3};
    const int golden[] = {2,5,8,12,3,6,9,12,0,4,10,12,1,7,11,12,
                          12,12,12,12,12,12,12,12};
    const int golden_experts[] = {0,1,2,3,0,0};
    int sorted[24], expert_ids[6], total = -1;
    align(ids,12,4,4,sorted,24,expert_ids,&total);
    if (total != 16 || !std::equal(sorted,sorted+24,golden) ||
        !std::equal(expert_ids,expert_ids+6,golden_experts)) {
        std::puts("FAIL: literal analytical fixture"); return 1;
    }
    int cases = 0;
    const int sizes[] = {0,1,31,32,33,511,1023,1024,1025,32768};
    for (int E : {32,64,65,128}) for (int block : {1,4,32}) for (int n : sizes) {
        std::vector<int> input(n), map(E);
        for (int i = 0; i < n; ++i) input[i] = (i*17+3)%E;
        for (int e = 0; e < E; ++e) map[e] = e%5 == 0 ? -1 : e/2;
        for (int with_map = 0; with_map < 2; ++with_map) {
            const int size = capacity(n,E,block);
            // Poison the output before each call to detect incomplete fills.
            std::vector<int> actual(size,-99), labels(ceildiv(size,block),-99);
            int count = -99;
            const int* mapping = with_map ? map.data() : nullptr;
            align(input.data(),n,E,block,actual.data(),size,labels.data(),&count,mapping);
            if (!reference_check(input.data(),n,E,block,actual.data(),size,labels.data(),count,mapping)) {
                std::printf("FAIL: independent sort n=%d E=%d block=%d map=%d\n",n,E,block,with_map);
                return 1;
            }
            ++cases;
        }
    }
    // Confirm the independent check rejects missing/duplicated tokens and labels.
    sorted[0] = sorted[1];
    if (reference_check(ids,12,4,4,sorted,24,expert_ids,total)) {
        std::puts("FAIL: corrupted result was accepted"); return 1;
    }
    // Inputs beyond the expert range are skipped, as in the large CUDA path.
    const int invalid[] = {0,128,127,-1,2};
    std::vector<int> actual(capacity(5,128,32)), labels(ceildiv(actual.size(),32));
    align(invalid,5,128,32,actual.data(),actual.size(),labels.data(),&total);
    if (!reference_check(invalid,5,128,32,actual.data(),actual.size(),labels.data(),total)) {
        std::puts("FAIL: invalid expert filtering"); return 1;
    }
    std::printf("PASS: analytical fixture, %d independent sort/map/boundary cases, corruption rejection, filtering\n",cases);
    return 0;
}
