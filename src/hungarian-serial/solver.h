#pragma once
#include <cstdint>
#include <cstddef>
#include <utility>
#include <vector>

struct Assignment {
    std::vector<int> column_at_row;
    std::vector<int64_t> row_potential, column_potential;
};
struct Workspace {
    std::vector<int> star_row, star_col, prime;
    std::vector<unsigned char> cover_row, cover_col;
    std::vector<size_t> zeros;
    std::vector<std::pair<int,int>> path;
};
Workspace make_workspace(int n);
void solve_six_steps(std::vector<int64_t>& slack, int n, Workspace& workspace);
// All matrices are column-major, matching h_cost[column][row] in CUDA.
Assignment solve_six_steps(std::vector<int64_t>& slack, int n);
Assignment solve_oracle(const std::vector<int32_t>& cost, int n);
int64_t assignment_cost(const std::vector<int32_t>& cost, int n, const Assignment& a);
bool verify_assignment(const std::vector<int32_t>& cost, int n,
                       const Assignment& a, const Assignment& oracle);
