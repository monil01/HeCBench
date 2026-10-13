// Modified serial translation of hungarian-cuda (MIT; see LICENSE).
#include "solver.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

Workspace make_workspace(int n) {
    if (n <= 0) throw std::runtime_error("Invalid workspace dimension");
    Workspace w;
    w.star_row.resize(n); w.star_col.resize(n); w.prime.resize(n);
    w.cover_row.resize(n); w.cover_col.resize(n);
    w.zeros.reserve(static_cast<size_t>(n)*n);
    w.path.reserve(static_cast<size_t>(2)*n+1);
    return w;
}

void solve_six_steps(std::vector<int64_t>& slack, int n, Workspace& workspace) {
    if (n <= 0 || slack.size() != static_cast<size_t>(n)*n)
        throw std::runtime_error("Invalid square matrix extent");
    const int64_t inf = std::numeric_limits<int64_t>::max();
    auto& star_row = workspace.star_row;
    auto& star_col = workspace.star_col;
    auto& prime = workspace.prime;
    auto& cover_row = workspace.cover_row;
    auto& cover_col = workspace.cover_col;
    auto& zeros = workspace.zeros;
    auto& path = workspace.path;
    if (star_row.size() != static_cast<size_t>(n) || star_col.size() != static_cast<size_t>(n) ||
        prime.size() != static_cast<size_t>(n) || cover_row.size() != static_cast<size_t>(n) ||
        cover_col.size() != static_cast<size_t>(n)) throw std::runtime_error("Workspace size mismatch");
    std::fill(star_row.begin(),star_row.end(),-1);
    std::fill(star_col.begin(),star_col.end(),-1);
    std::fill(cover_row.begin(),cover_row.end(),0);
    std::fill(cover_col.begin(),cover_col.end(),0);
    zeros.clear();
    // Step1: subtract each row minimum, then each column minimum.
    for (int r = 0; r < n; ++r) {
        int64_t minimum = inf;
        for (int c = 0; c < n; ++c) minimum = std::min(minimum,slack[static_cast<size_t>(c)*n+r]);
        for (int c = 0; c < n; ++c) slack[static_cast<size_t>(c)*n+r] -= minimum;
    }
    for (int c = 0; c < n; ++c) {
        int64_t minimum = inf;
        for (int r = 0; r < n; ++r) minimum = std::min(minimum,slack[static_cast<size_t>(c)*n+r]);
        for (int r = 0; r < n; ++r) slack[static_cast<size_t>(c)*n+r] -= minimum;
    }
    for (size_t i = 0; i < slack.size(); ++i) if (slack[i] == 0) zeros.push_back(i);
    // Step2: greedily star nonconflicting zeros, in deterministic column order.
    for (size_t z : zeros) {
        const int r = z%n, c = z/n;
        if (star_row[r] < 0 && star_col[c] < 0) { star_row[r] = c; star_col[c] = r; }
    }
    for (;;) {
        // Step3: clear covers, then cover columns with a star.
        std::fill(cover_row.begin(),cover_row.end(),0);
        std::fill(cover_col.begin(),cover_col.end(),0);
        int matches = 0;
        for (int c = 0; c < n; ++c) if (star_col[c] >= 0) { cover_col[c] = 1; ++matches; }
        if (matches == n) return;
        std::fill(prime.begin(),prime.end(),-1);
        int end_row = -1, end_col = -1;
        while (end_row < 0) {
            // Step4: prime an uncovered zero; cover its starred row and
            // uncover that star's column, or start an augmenting path.
            int r0 = -1, c0 = -1;
            for (size_t z : zeros) {
                const int r = z%n, c = z/n;
                if (!cover_row[r] && !cover_col[c]) { r0 = r; c0 = c; break; }
            }
            if (r0 >= 0) {
                prime[r0] = c0;
                if (star_row[r0] < 0) { end_row = r0; end_col = c0; break; }
                cover_row[r0] = 1; cover_col[star_row[r0]] = 0;
                continue;
            }
            // Step6: uncovered minimum; add to covered rows and subtract
            // from uncovered columns. Recompress all zeros afterwards.
            int64_t delta = inf;
            for (int c = 0; c < n; ++c) if (!cover_col[c])
                for (int r = 0; r < n; ++r) if (!cover_row[r])
                    delta = std::min(delta,slack[static_cast<size_t>(c)*n+r]);
            if (delta <= 0 || delta == inf) throw std::runtime_error("No positive uncovered minimum");
            zeros.clear();
            for (int c = 0; c < n; ++c) for (int r = 0; r < n; ++r) {
                int64_t& value = slack[static_cast<size_t>(c)*n+r];
                if (cover_row[r] && cover_col[c]) value += delta;
                if (!cover_row[r] && !cover_col[c]) value -= delta;
                if (value == 0) zeros.push_back(static_cast<size_t>(c)*n+r);
            }
        }
        // Step5: alternate prime/star edges; invert the path's stars.
        path.clear();
        path.emplace_back(end_row,end_col);
        int c = end_col;
        while (star_col[c] >= 0) {
            const int r = star_col[c];
            path.emplace_back(r,c);
            c = prime[r];
            if (c < 0) throw std::runtime_error("Missing prime on alternating path");
            path.emplace_back(r,c);
        }
        for (size_t i = 1; i < path.size(); i += 2) {
            star_row[path[i].first] = -1; star_col[path[i].second] = -1;
        }
        for (size_t i = 0; i < path.size(); i += 2) {
            star_row[path[i].first] = path[i].second; star_col[path[i].second] = path[i].first;
        }
    }
}

Assignment solve_six_steps(std::vector<int64_t>& slack, int n) {
    Workspace workspace = make_workspace(n);
    solve_six_steps(slack,n,workspace);
    return {workspace.star_row,{}, {}};
}

// Independent primal-dual shortest-augmenting-path solver: maintains potentials
// and column distances, without a slack matrix, starred zeros, or line covers.
Assignment solve_oracle(const std::vector<int32_t>& cost, int n) {
    if (n <= 0 || cost.size() != static_cast<size_t>(n)*n)
        throw std::runtime_error("Invalid oracle matrix extent");
    const int64_t inf = std::numeric_limits<int64_t>::max()/4;
    std::vector<int64_t> u(n+1,0), v(n+1,0), distance(n+1);
    std::vector<int> row_at_column(n+1,0), previous(n+1,0);
    std::vector<unsigned char> visited(n+1);
    for (int row = 1; row <= n; ++row) {
        row_at_column[0] = row;
        int column = 0;
        std::fill(distance.begin(),distance.end(),inf);
        std::fill(visited.begin(),visited.end(),0);
        do {
            visited[column] = 1;
            const int r = row_at_column[column];
            int next = 0;
            int64_t delta = inf;
            for (int c = 1; c <= n; ++c) if (!visited[c]) {
                const int64_t reduced = static_cast<int64_t>(cost[static_cast<size_t>(c-1)*n+r-1])-u[r]-v[c];
                if (reduced < distance[c]) { distance[c] = reduced; previous[c] = column; }
                if (distance[c] < delta) { delta = distance[c]; next = c; }
            }
            if (!next) throw std::runtime_error("Oracle augmenting path absent");
            for (int c = 0; c <= n; ++c) {
                if (visited[c]) { u[row_at_column[c]] += delta; v[c] -= delta; }
                else distance[c] -= delta;
            }
            column = next;
        } while (row_at_column[column] != 0);
        do {
            const int before = previous[column];
            row_at_column[column] = row_at_column[before];
            column = before;
        } while (column);
    }
    Assignment result;
    result.column_at_row.resize(n,-1);
    for (int c = 1; c <= n; ++c) result.column_at_row[row_at_column[c]-1] = c-1;
    result.row_potential.assign(u.begin()+1,u.end());
    result.column_potential.assign(v.begin()+1,v.end());
    return result;
}

int64_t assignment_cost(const std::vector<int32_t>& cost, int n, const Assignment& a) {
    if (a.column_at_row.size() != static_cast<size_t>(n)) throw std::runtime_error("Assignment size mismatch");
    std::vector<unsigned char> seen(n,0);
    int64_t sum = 0;
    for (int r = 0; r < n; ++r) {
        const int c = a.column_at_row[r];
        if (c < 0 || c >= n || seen[c]) throw std::runtime_error("Assignment is not a permutation");
        seen[c] = 1;
        sum += cost[static_cast<size_t>(c)*n+r];
    }
    return sum;
}

bool verify_assignment(const std::vector<int32_t>& cost, int n,
                       const Assignment& a, const Assignment& oracle) {
    const int64_t value = assignment_cost(cost,n,a);
    if (value != assignment_cost(cost,n,oracle)) return false;
    if (oracle.row_potential.size() != static_cast<size_t>(n) ||
        oracle.column_potential.size() != static_cast<size_t>(n)) return false;
    int64_t dual = 0;
    for (int i = 0; i < n; ++i) dual += oracle.row_potential[i]+oracle.column_potential[i];
    if (dual != value) return false;
    for (int c = 0; c < n; ++c) for (int r = 0; r < n; ++r) {
        const int64_t bound = oracle.row_potential[r]+oracle.column_potential[c];
        if (bound > cost[static_cast<size_t>(c)*n+r]) return false;
        if (a.column_at_row[r] == c && bound != cost[static_cast<size_t>(c)*n+r]) return false;
    }
    return true;
}
