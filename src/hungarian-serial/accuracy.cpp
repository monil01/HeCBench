#include "solver.h"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>

static int64_t exhaustive(const std::vector<int32_t>& cost, int n) {
    std::vector<int> columns(n);
    std::iota(columns.begin(),columns.end(),0);
    int64_t best = INT64_MAX;
    do {
        int64_t value = 0;
        for (int r = 0; r < n; ++r) value += cost[static_cast<size_t>(columns[r])*n+r];
        best = std::min(best,value);
    } while (std::next_permutation(columns.begin(),columns.end()));
    return best;
}
static bool check(const std::vector<int32_t>& cost, int n, bool brute) {
    std::vector<int64_t> slack(cost.begin(),cost.end());
    const Assignment a = solve_six_steps(slack,n), b = solve_oracle(cost,n);
    if (!verify_assignment(cost,n,a,b)) return false;
    return !brute || assignment_cost(cost,n,a) == exhaustive(cost,n);
}
int main() {
    // Named literal analytical fixture, intentionally nonsymmetric to test layout.
    const std::vector<int32_t> fixture = {4,2,3,1,0,2,3,5,2};
    if (!check(fixture,3,true)) return 1;
    std::vector<int64_t> slack(fixture.begin(),fixture.end());
    const Assignment a = solve_six_steps(slack,3);
    if (assignment_cost(fixture,3,a) != 5) return 1;
    std::mt19937 generator(92345);
    std::uniform_int_distribution<int> distribution(-17,23);
    int cases = 1;
    for (int n = 1; n <= 8; ++n) {
        for (int test = 0; test < 24; ++test) {
            std::vector<int32_t> cost(n*n);
            for (int32_t& v : cost) v = distribution(generator);
            if (!check(cost,n,true)) { std::printf("FAIL: exhaustive n=%d test=%d\n",n,test); return 1; }
            ++cases;
        }
        for (int32_t value : {0,7,INT_MAX,INT_MIN}) {
            const std::vector<int32_t> cost(n*n,value);
            if (!check(cost,n,true)) return 1;
            ++cases;
        }
    }
    // Padded fixture uses the source INT_MAX sentinel and zero dummy diagonal.
    for (int n : {8,32,64,128}) {
        std::vector<int32_t> cost(n*n,INT_MAX);
        const int real = n-3;
        for (int c = 0; c < n; ++c) for (int r = 0; r < n; ++r)
            if (c < real && r < real) cost[c*n+r] = distribution(generator);
            else if (c == r) cost[c*n+r] = 0;
        if (!check(cost,n,n==8)) return 1;
        ++cases;
    }
    // The oracle must reject a non-permutation and an incorrect dual certificate.
    Assignment damaged = a;
    damaged.column_at_row[0] = damaged.column_at_row[1];
    bool rejected = false;
    try { assignment_cost(fixture,3,damaged); } catch (const std::runtime_error&) { rejected = true; }
    if (!rejected) return 1;
    Assignment oracle = solve_oracle(fixture,3);
    ++oracle.row_potential[0];
    if (verify_assignment(fixture,3,a,oracle)) return 1;
    std::printf("PASS: %d independent optimality cases; exhaustive permutations through n=8, signed extremes, padded matrices, dual/permutation corruption rejection\n",cases);
    return 0;
}
