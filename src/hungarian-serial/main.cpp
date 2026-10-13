// Modified serial host driver for hungarian-cuda (MIT; see LICENSE).
#include "solver.h"
#include <chrono>
#include <climits>
#include <cstdio>
#include <ctime>
#include <random>
#include <stdexcept>

#ifdef USE_TEST_MATRIX
static constexpr int n = 4, user_n = 4, range = 4, n_tests = 1;
#elif defined(_n_)
#ifndef _range_
#error "_n_ requires _range_, as in the CUDA source"
#endif
static constexpr int n = _n_, user_n = n, range = _range_, n_tests = 100;
#else
static constexpr int n = 1024, user_n = 1000, range = n, n_tests = 10;
#endif
static_assert(n >= 4 && n <= 8192 && (n&(n-1)) == 0,"CUDA contract requires a supported power-of-two size");
static_assert(range > 0,"Random range must be positive");
#ifdef CHAR_DATA_TYPE
static constexpr int32_t max_data = 255;
#else
static constexpr int32_t max_data = INT_MAX;
#endif

int main(int argc, char** argv) {
    if (argc != 2) { std::printf("Usage: %s <output file>\n",argv[0]); return 1; }
    FILE* file = std::freopen(argv[1],"w",stdout);
    if (!file) { std::perror("Error opening the output file!\n"); return 1; }
    try {
        const std::time_t now = std::time(nullptr);
        std::printf("%s\n",std::ctime(&now)); std::fflush(file);
        int64_t total_ns = 0;
        std::default_random_engine generator(45345);
        std::uniform_int_distribution<int> distribution(0,range-1);
        std::vector<int32_t> cost(static_cast<size_t>(n)*n);
        std::vector<int64_t> slack(cost.size());
        Workspace workspace = make_workspace(n);
        for (int test = 0; test < n_tests; ++test) {
#ifndef USE_TEST_MATRIX
            std::printf("\n\n\n\ntest %d\n",test); std::fflush(file);
#endif
            for (int c = 0; c < n; ++c) for (int r = 0; r < n; ++r) {
                int32_t v;
#ifdef USE_TEST_MATRIX
                v = (c+1)*(r+1);
#else
                v = c < user_n && r < user_n ? distribution(generator) : c == r ? 0 : max_data;
#endif
#ifdef CHAR_DATA_TYPE
                v = static_cast<unsigned char>(v);
#endif
                cost[static_cast<size_t>(c)*n+r] = v;
                slack[static_cast<size_t>(c)*n+r] = v;
            }
            // Cost-to-slack copy above is outside timing, like cudaMemcpyToSymbol.
            const auto start = std::chrono::steady_clock::now();
            solve_six_steps(slack,n,workspace);
            const auto stop = std::chrono::steady_clock::now();
            const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
            total_ns += ns;
            std::printf("Total kernel execution time of the Hungarian algorithm %f (s)\n",ns*1e-9f);
            std::fflush(file);
            const Assignment solution{workspace.star_row,{}, {}};
            const Assignment oracle = solve_oracle(cost,n);
            if (!verify_assignment(cost,n,solution,oracle)) throw std::runtime_error("Independent optimality check failed");
            const int64_t value = assignment_cost(cost,n,solution);
            if (value > INT_MAX || value < INT_MIN) throw std::runtime_error("Total cost exceeds source int output range");
            std::printf("Total cost is \t %d \n",static_cast<int>(value));
            std::fflush(file);
        }
        std::fclose(file);
        std::fprintf(stderr,"Total kernel time for all test cases %lf (s)\n",total_ns*1e-9);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"hungarian: %s\n",e.what());
        std::fclose(file); return 1;
    }
}
