// Plain host translation of src/moe-align-cuda/main.cu.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

static_assert(sizeof(int) == 4, "moe-align requires 32-bit int");

static int ceildiv(int n, int d) { return n / d + (n % d != 0); }

static int capacity(int n, int experts, int block) {
    int size = ceildiv(n + experts * (block - 1), block) * block;
    if (n < experts) size = std::min(n * block, size);
    return size;
}

static void randperm(int* ids, int topk, int m, int n) {
    std::vector<int> v(n);
    for (int i = 0; i < n; ++i) v[i] = i;
    std::mt19937 gen(19937);
    for (int i = 0; i < m; ++i) {
        std::shuffle(v.begin(), v.end(), gen);
        for (int j = 0; j < topk; ++j) {
            ids[i * topk + j] = v[j];
#ifdef DEBUG
            std::printf("%d ", v[j]);
#endif
        }
#ifdef DEBUG
        std::printf("\n");
#endif
    }
}

static int mapped_expert(int id, int experts, const int* map) {
    if (id < 0 || id >= experts) return -1;
    const int e = map ? map[id] : id;
    if (e == -1) return -1;
    if (e < 0 || e >= experts) throw std::runtime_error("Invalid expert map");
    return e;
}

// All callable CUDA wrapper paths use model_offset=0, token_mask=nullptr,
// inactive_expert_id=0. The optional expert map is retained.
static void align(const int* ids, int n, int experts, int block,
                  int* sorted, int size, int* expert_ids, int* total,
                  const int* map = nullptr) {
    const bool small = n < 1024 && experts <= 64;
    std::vector<int> counts(experts, 0), prefix(experts + 1, 0);
    std::fill(sorted, sorted + size, n);
    std::fill(expert_ids, expert_ids + ceildiv(size, block), 0);
    for (int i = 0; i < n; ++i) {
        const int e = mapped_expert(ids[i], experts, map);
        if (e != -1) ++counts[e];
    }
    for (int e = 0; e < experts; ++e) {
        prefix[e + 1] = prefix[e] + ceildiv(counts[e], block) * block;
    }
    *total = prefix[experts];
    if (*total > size) throw std::runtime_error("Output capacity too small");
    for (int e = 0; e < experts; ++e)
        for (int b = prefix[e] / block; b < prefix[e + 1] / block; ++b)
            expert_ids[b] = e;
    // Small GPU path builds per-thread prefixes: thread t precedes t+1,
    // and thread t visits t,t+stride,... . Preserve that order exactly.
    if (small) {
        const int stride = std::max(experts, 32);
        for (int tid = 0; tid < stride; ++tid)
            for (int i = tid; i < n; i += stride) {
                const int e = mapped_expert(ids[i], experts, map);
                if (e != -1) sorted[prefix[e]++] = i;
            }
    } else {
        // CUDA atomic scatter has no specified ordering within an expert.
        // Sequential token order is the deterministic serial representative.
        for (int i = 0; i < n; ++i) {
            const int e = mapped_expert(ids[i], experts, map);
            if (e != -1) sorted[prefix[e]++] = i;
        }
    }
}

// Independent oracle: sort assignment records, append each expert's padding,
// and derive block labels from those records. Does not call align or histogram.
static bool reference_check(const int* ids, int n, int experts, int block,
                            const int* sorted, int size, const int* expert_ids,
                            int total, const int* map = nullptr) {
    std::vector<std::pair<int, int>> entries;
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= experts) continue;
        const int e = map ? map[ids[i]] : ids[i];
        if (e == -1) continue;
        if (e < 0 || e >= experts) return false;
        entries.emplace_back(e, i);
    }
    const int stride = n < 1024 && experts <= 64 ? std::max(experts, 32) : 0;
    std::sort(entries.begin(), entries.end(), [stride](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first < b.first;
        if (stride && a.second % stride != b.second % stride)
            return a.second % stride < b.second % stride;
        return a.second < b.second;
    });
    std::vector<int> expected_sorted, expected_experts;
    size_t begin = 0;
    while (begin < entries.size()) {
        size_t end = begin;
        while (end < entries.size() && entries[end].first == entries[begin].first) {
            expected_sorted.push_back(entries[end].second);
            ++end;
        }
        const size_t count = end - begin;
        size_t padded = count;
        while (padded % block) { expected_sorted.push_back(n); ++padded; }
        for (size_t b = 0; b < padded / block; ++b)
            expected_experts.push_back(entries[begin].first);
        begin = end;
    }
    if (total != static_cast<int>(expected_sorted.size()) || total > size) return false;
    expected_sorted.resize(size, n);
    expected_experts.resize(ceildiv(size, block), 0);
    for (int i = 0; i < size; ++i) if (sorted[i] != expected_sorted[i]) return false;
    for (size_t i = 0; i < expected_experts.size(); ++i)
        if (expert_ids[i] != expected_experts[i]) return false;
    return true;
}

static bool source_check(const std::vector<int>& ids, const std::vector<int>& sorted,
                         const std::vector<int>& experts, int total, int E, int block) {
    bool ok = true;
    if (total % block) {
        std::puts("Error: num_tokens_post_pad should be divisible by block_size"); ok = false;
    }
    if (total < static_cast<int>(ids.size())) {
        std::puts("Error: num_tokens_post_pad should be at least total_tokens"); ok = false;
    }
    for (int e : experts) if (e < 0 || e >= E) {
        std::puts("Error: expert_ids should contain valid expert indices"); ok = false; break;
    }
    for (size_t t = 0; t < sorted.size(); ++t) {
        const int v = sorted[t];
        if (v == static_cast<int>(ids.size())) continue;
        if (v < 0 || v >= static_cast<int>(ids.size()) || experts[t / block] != ids[v]) {
            ok = false; break;
        }
    }
    return ok;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::printf("Usage: %s <repeat>\n", argv[0]); return 1; }
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(argv[1], &end, 10);
    if (errno || end == argv[1] || *end || parsed <= 0 || parsed > INT_MAX) {
        std::fputs("repeat must be a positive integer\n", stderr); return 1;
    }
    const int repeat = static_cast<int>(parsed);
    try {
#ifdef DEBUG
        const int tokens[] = {4}, experts[] = {4}, topks[] = {3};
        const int block_size = 4;
#else
        const int tokens[] = {1, 3, 256, 4096, 8192};
        const int experts[] = {32, 128}, topks[] = {2, 3, 4};
        const int block_size = 32;
#endif
        bool all_ok = true;
        for (int m : tokens) for (int E : experts) for (int topk : topks) {
            const int n = m * topk, size = capacity(n, E, block_size);
            std::vector<int> ids(n), sorted(size), expert_ids(ceildiv(size, block_size));
            randperm(ids.data(), topk, m, E);
#ifdef DEBUG
            std::printf("max_num_tokens_padded: %d\n", size);
#endif
            int total = 0;
            const auto start = std::chrono::steady_clock::now();
            for (int r = 0; r < repeat; ++r)
                align(ids.data(), n, E, block_size, sorted.data(), size, expert_ids.data(), &total);
            const auto stop = std::chrono::steady_clock::now();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
            std::printf("Average execution time of the kernels (tokens %d, topk: %d, expert: %d, block_size %d): %f (us)\n",
                        m, topk, E, block_size, (ns * 1e-3f) / repeat);
#ifdef DEBUG
            std::printf("actual sorted ids: ");
            for (int v : sorted) std::printf("%d ", v);
            std::printf("\nactual expert ids: ");
            for (int e : expert_ids) std::printf("%d ", e);
            std::printf("\nactual number of tokens: %d\n", total);
#endif
            bool ok = source_check(ids, sorted, expert_ids, total, E, block_size);
            if (!reference_check(ids.data(), n, E, block_size, sorted.data(), size, expert_ids.data(), total)) {
                std::puts("Error: independent sorted-record reference mismatch"); ok = false;
            }
            std::puts(ok ? "PASS" : "FAIL");
            all_ok = all_ok && ok;
        }
        return all_ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "moe-align: %s\n", e.what()); return 1;
    }
}
