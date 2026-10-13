#include <cstdio>
#include <tuple>
#include "alignment.h"

// Independent full H matrix. Enumerate every possible affine gap length
// instead of maintaining production rolling E/F recurrences. Wide integers
// and a closed-form permutation rank independently model the source ties.
static int reverse_five(int value) {
    int result = 0;
    for (int i = 0; i < 5; ++i) { result = result * 2 + (value & 1); value /= 2; }
    return result;
}

static int tie_rank(int column) {
    const int lane = column - 1;
    return 32 * reverse_five(lane / 32) + reverse_five(lane % 32);
}

static EndPoint reference_pass(const std::string& ref, const std::string& query, bool reverse) {
    if (ref.empty() || query.empty()) return {};
    const bool swapped = ref.size() < query.size();
    std::string a = swapped ? query : ref, b = swapped ? ref : query;
    if (reverse) { std::reverse(a.begin(), a.end()); std::reverse(b.begin(), b.end()); }
    const int rows = int(a.size()), cols = int(b.size());
    std::vector<int64_t> h(size_t(rows + 1) * (cols + 1), 0);
    int64_t best = 0;
    int best_i = 0, best_j = 0;
    for (int i = 1; i <= rows; ++i) {
        for (int j = 1; j <= cols; ++j) {
            const size_t at = size_t(i) * (cols + 1) + j;
            int64_t value = std::max(int64_t(0), h[at - cols - 2] +
                blosum62[encode_amino(a[i - 1])][encode_amino(b[j - 1])]);
            for (int gap = 1; gap <= i; ++gap)
                value = std::max(value, h[size_t(i - gap) * (cols + 1) + j] - 6 - (gap - 1));
            for (int gap = 1; gap <= j; ++gap)
                value = std::max(value, h[size_t(i) * (cols + 1) + j - gap] - 6 - (gap - 1));
            h[at] = value;
            const int ri = reverse ? rows - i : i, rj = reverse ? cols - j : j;
            bool preferred = false;
            if (best == value && value > 0) {
                if (reverse) preferred = rj > best_j || (rj == best_j && ri > best_i);
                else preferred = ri < best_i || (ri == best_i && tie_rank(rj) < tie_rank(best_j));
            }
            if (value > best || preferred) { best = value; best_i = ri; best_j = rj; }
        }
    }
    return swapped ? EndPoint{int16_t(best), int16_t(best_j), int16_t(best_i)} :
                     EndPoint{int16_t(best), int16_t(best_i), int16_t(best_j)};
}

static Alignment reference_alignment(const std::string& a, const std::string& b) {
    const EndPoint end = reference_pass(a, b, false);
    const EndPoint begin = reference_pass(a.substr(0, end.ref), b.substr(0, end.query), true);
    return {end.score, begin.ref, end.ref, begin.query, end.query};
}

static bool equal(Alignment a, Alignment b) {
    return std::tie(a.score,a.ref_begin,a.ref_end,a.query_begin,a.query_end) ==
           std::tie(b.score,b.ref_begin,b.ref_end,b.query_begin,b.query_end);
}

static bool check(const std::string& a, const std::string& b) {
    const Alignment actual = align_pair(encode_sequence(a), encode_sequence(b));
    const Alignment expected = reference_alignment(a, b);
    if (!equal(actual, expected)) {
        std::printf("FAIL pair %s / %s: actual %d %d %d %d %d expected %d %d %d %d %d\n",
            a.c_str(),b.c_str(), actual.score,actual.ref_begin,actual.ref_end,actual.query_begin,actual.query_end,
            expected.score,expected.ref_begin,expected.ref_end,expected.query_begin,expected.query_end);
        return false;
    }
    return true;
}

static void enumerate(std::vector<std::string>& words, std::string prefix, int remaining) {
    words.push_back(prefix);
    if (!remaining) return;
    for (char c : std::string("ARW")) enumerate(words, prefix + c, remaining - 1);
}

int main() {
    // Hand-derived cases, including a profitable one-residue affine gap.
    const std::string a[] = {"AAAA","RRRR","WWW","ACDE","AR","WWWW"};
    const std::string b[] = {"AA","RR","WW","ACDE","RA","WWRWW"};
    const Alignment expected[] = {{8,0,2,0,2},{10,0,2,0,2},{22,0,2,0,2},
        {24,0,4,0,4},{5,1,2,0,1},{38,0,4,0,5}};
    unsigned cases = 0;
    for (int i = 0; i < 6; ++i) {
        if (!equal(align_pair(encode_sequence(a[i]), encode_sequence(b[i])), expected[i]) || !check(a[i], b[i])) return 1;
        ++cases;
    }
    std::vector<std::string> words;
    enumerate(words, "", 4);
    for (const auto& ref : words) for (const auto& query : words) {
        if (!check(ref, query)) return 1;
        ++cases;
    }
    uint32_t seed = 123; // independent fixture seed; source inputs have no RNG
    const std::string alphabet = "ARNDCQEGHILKMFPSTWYVBZX*";
    for (int test = 0; test < 128; ++test) {
        std::string ref, query;
        const int n = 1 + test % 40, m = 1 + (test * 17) % 40;
        for (int i = 0; i < n + m; ++i) {
            seed = 1664525u * seed + 1013904223u;
            (i < n ? ref : query).push_back(alphabet[seed % 24]);
        }
        if (!check(ref, query)) return 1;
        ++cases;
    }
    // Repeated A windows create tied endpoints across lanes and across warps.
    // Compare closed-form bit-reversal priority to the explicit shuffle tree.
    for (int n : {33,64,96,129,200}) {
        const std::string query(n, 'A');
        const std::string ref = std::string("WW") + std::string(n / 2, 'A') + "WW";
        if (!check(ref, query) || !check(query, ref)) return 1;
        cases += 2;
    }
    if (narrow_score(32768) != -32768 || narrow_score(-32769) != 32767 ||
        encode_amino('B') != 20 || encode_amino('Z') != 21 || encode_amino('X') != 22 ||
        encode_amino('*') != 23 || encode_amino('J') != 0 || encode_amino('U') != 0) return 1;
    std::printf("PASS independent full-matrix/gap-enumeration oracle: %u pairs, both passes/all coordinates, exhaustive short pairs, affine gaps and multiwarp ties\n", cases);
}
