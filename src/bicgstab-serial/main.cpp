/*
 * Serial translation of src/bicgstab-cuda/main.cu and utils.h.
 * Copyright 1993-2022 NVIDIA Corporation. All rights reserved.
 * Source notice retained in NOTICE.md.
 *
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, NVIDIA MAKES NO REPRESENTATION ABOUT THE
 * SUITABILITY OF THESE LICENSED DELIVERABLES FOR ANY PURPOSE. IT IS
 * PROVIDED "AS IS" WITHOUT EXPRESS OR IMPLIED WARRANTY OF ANY KIND.
 * NVIDIA DISCLAIMS ALL WARRANTIES WITH REGARD TO THESE LICENSED
 * DELIVERABLES, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY,
 * NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
 * NOTWITHSTANDING ANY TERMS OR CONDITIONS TO THE CONTRARY IN THE
 * LICENSE AGREEMENT, IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY
 * SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, OR ANY
 * DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
 * WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS
 * ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE
 * OF THESE LICENSED DELIVERABLES.
 *
 * U.S. Government End Users. These Licensed Deliverables are a
 * "commercial item" as that term is defined at 48 C.F.R. 2.101 (OCT
 * 1995), consisting of "commercial computer software" and "commercial
 * computer software documentation" as such terms are used in 48
 * C.F.R. 12.212 (SEPT 1995) and is provided to the U.S. Government
 * only as a commercial end item. Consistent with 48 C.F.R.12.212 and
 * 48 C.F.R. 227.7202-1 through 227.7202-4 (JUNE 1995), all
 * U.S. Government End Users acquire the Licensed Deliverables with
 * only those rights set forth herein.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Entry { int row, col; double value; };
struct Matrix {
    int n;
    std::vector<int> rows, cols;
    std::vector<double> values;
};

static Matrix read_matrix(const char* path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("Error: unable to open the file ") + path);
    std::string line, magic, object, format, type, structure;
    std::getline(in, line);
    std::istringstream header(line);
    header >> magic >> object >> format >> type >> structure;
    if (magic != "%%MatrixMarket")
        throw std::runtime_error("Unsupported file format. Only MTX format is supported");
    if (type != "real") throw std::runtime_error("Only real (double) matrices are supported");
    if (object != "matrix" || format != "coordinate")
        throw std::runtime_error("Only coordinate matrices are supported");
    while (std::getline(in, line) && !line.empty() && line[0] == '%') {}
    int m, n, count;
    std::istringstream dimensions(line);
    if (!(dimensions >> m >> n >> count) || m <= 0 || n <= 0 || count < 0 ||
        count > std::numeric_limits<int>::max() / 2)
        throw std::runtime_error("Invalid matrix dimensions");
    const bool symmetric = structure == "symmetric";
    std::printf("\nmatrix name: %s\nnum. rows:   %d\nnum. cols:   %d\nnnz:         %d\nstructure:   %s\n\n",
                path, m, n, symmetric ? 2 * count : count, symmetric ? "symmetric" : "unsymmetric");
    if (m != n) throw std::runtime_error("the input matrix must be square");
    if (!symmetric) throw std::runtime_error("the input matrix must be symmetric");
    std::printf("Matrix parsing...\n");
    std::vector<Entry> entries;
    entries.reserve(size_t(count) * 2);
    for (int p = 0; p < count; ++p) {
        int row, col;
        double value;
        if (!(in >> row >> col >> value) || row < 1 || row > m || col < 1 || col > n)
            throw std::runtime_error("Invalid matrix entry");
        --row; --col;
        entries.push_back({row, col, value});
        if (row != col) entries.push_back({col, row, value});
    }
    // Sorting columns makes ILU(0)'s lower dependencies explicit; CUDA's
    // parser sorts rows only. No diagonal mirroring or fill entries are added.
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        return a.row < b.row || (a.row == b.row && a.col < b.col);
    });
    Matrix a;
    a.n = n;
    a.rows.assign(size_t(n) + 1, 0);
    for (size_t p = 0; p < entries.size(); ++p) {
        const Entry& e = entries[p];
        if (p && entries[p-1].row == e.row && entries[p-1].col == e.col)
            throw std::runtime_error("Duplicate matrix coordinate");
        ++a.rows[e.row + 1];
        a.cols.push_back(e.col);
        a.values.push_back(e.value);
    }
    for (int i = 0; i < n; ++i) a.rows[i+1] += a.rows[i];
    return a;
}

static int find_column(const Matrix& a, int row, int col) {
    auto first = a.cols.begin() + a.rows[row];
    auto last = a.cols.begin() + a.rows[row+1];
    auto pos = std::lower_bound(first, last, col);
    return pos != last && *pos == col ? int(pos - a.cols.begin()) : -1;
}

static std::vector<double> ilu0(const Matrix& a, std::vector<int>& diagonal) {
    std::vector<double> lu = a.values;
    diagonal.resize(a.n);
    for (int i = 0; i < a.n; ++i) {
        diagonal[i] = find_column(a, i, i);
        if (diagonal[i] < 0) throw std::runtime_error("ILU0 structural zero pivot at row " + std::to_string(i));
    }
    for (int i = 0; i < a.n; ++i) {
        for (int p = a.rows[i]; p < diagonal[i]; ++p) {
            const int j = a.cols[p];
            lu[p] /= lu[diagonal[j]];
            for (int q = diagonal[j] + 1; q < a.rows[j+1]; ++q) {
                const int target = find_column(a, i, a.cols[q]);
                if (target >= 0) lu[target] -= lu[p] * lu[q];
            }
        }
        if (lu[diagonal[i]] == 0.0)
            throw std::runtime_error("ILU0 numerical zero pivot at row " + std::to_string(i));
    }
    return lu;
}

static void multiply(const Matrix& a, const std::vector<double>& x, std::vector<double>& y) {
    for (int i = 0; i < a.n; ++i) {
        double sum = 0;
        for (int p = a.rows[i]; p < a.rows[i+1]; ++p) sum += a.values[p] * x[a.cols[p]];
        y[i] = sum;
    }
}

static void precondition(const Matrix& a, const std::vector<double>& lu,
                         const std::vector<int>& diagonal, const std::vector<double>& rhs,
                         std::vector<double>& tmp, std::vector<double>& result) {
    for (int i = 0; i < a.n; ++i) {
        double sum = rhs[i];
        for (int p = a.rows[i]; p < diagonal[i]; ++p) sum -= lu[p] * tmp[a.cols[p]];
        tmp[i] = sum; // L has implicit unit diagonal.
    }
    for (int i = a.n - 1; i >= 0; --i) {
        double sum = tmp[i];
        for (int p = diagonal[i] + 1; p < a.rows[i+1]; ++p) sum -= lu[p] * result[a.cols[p]];
        result[i] = sum / lu[diagonal[i]];
    }
}

static double dot(const std::vector<double>& x, const std::vector<double>& y) {
    double sum = 0;
    for (size_t i = 0; i < x.size(); ++i) sum += x[i] * y[i];
    return sum;
}

// Scaled sum-of-squares, like a BLAS norm, avoiding unnecessary overflow.
static double norm(const std::vector<double>& x) {
    double scale = 0, sum = 1;
    for (double v : x) {
        const double av = std::fabs(v);
        if (!std::isfinite(av)) return av;
        if (av == 0) continue;
        if (scale < av) { const double ratio = scale / av; sum = 1 + sum * ratio * ratio; scale = av; }
        else { const double ratio = av / scale; sum += ratio * ratio; }
    }
    return scale * std::sqrt(sum);
}

static void axpy(double alpha, const std::vector<double>& x, std::vector<double>& y) {
    for (size_t i = 0; i < x.size(); ++i) y[i] += alpha * x[i];
}

#ifdef NDEBUG
#define PRINT_INFO(var) ((void)0)
#else
#define PRINT_INFO(var) std::printf("  " #var ": %f\n", var)
#endif

static double solve(const Matrix& a, const std::vector<double>& lu,
                    const std::vector<int>& diagonal, const std::vector<double>& b,
                    std::vector<double>& x, int max_iterations, int verbose) {
    const int m = a.n;
    std::vector<double> r0(m), r(m), p(m), p_aux(m), s(m), s_aux(m), v(m), t(m), tmp(m);
    multiply(a, x, r0);
    for (int j = 0; j < m; ++j) r0[j] = b[j] - r0[j];
    double delta = dot(r0, r0), delta_prev = delta, alpha = 0, omega = 0;
    r = r0;
    double nrm_R = norm(r0);
    const double threshold = 1e-10 * nrm_R;
    if (verbose) std::printf("  Initial Residual: Norm %e' threshold %e\n", nrm_R, threshold);
    for (int i = 1; i <= max_iterations; ++i) {
        if (verbose) std::printf("  Iteration = %d; Error Norm = %e\n", i, nrm_R);
        p = r; // Preserve CUDA's unconditional overwrite, including i>1.
        if (i > 1) {
            delta = dot(r0, r);
            const double beta = (delta / delta_prev) * (alpha / omega);
            delta_prev = delta;
            axpy(-omega, v, p);
            for (double& value : p) value *= beta;
            axpy(1.0, r, p);
        }
        precondition(a, lu, diagonal, p, tmp, p_aux);
        multiply(a, p_aux, v);
        alpha = delta / dot(r0, v);
        if (verbose) { PRINT_INFO(delta); PRINT_INFO(alpha); }
        axpy(alpha, p_aux, x);
        s = r;
        axpy(-alpha, v, s);
        const double nrm_S = norm(s);
        if (verbose) PRINT_INFO(nrm_S);
        if (nrm_S < threshold) break;
        precondition(a, lu, diagonal, s, tmp, s_aux);
        multiply(a, s_aux, t);
        omega = dot(t, s) / dot(t, t);
        if (verbose) PRINT_INFO(omega);
        axpy(omega, s_aux, x);
        r = s;
        axpy(-omega, t, r);
        nrm_R = norm(r);
        if (verbose) PRINT_INFO(nrm_R);
        if (nrm_R < threshold) break;
    }
    if (verbose) std::printf("Check Solution\n");
    multiply(a, x, r);
    for (int i = 0; i < m; ++i) r[i] = b[i] - r[i];
    return norm(r);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::printf("Usage: %s <matrix.mtx> <maximum number of iterations> <verbose output>\n", argv[0]);
        return EXIT_FAILURE;
    }
    try {
        const Matrix a = read_matrix(argv[1]);
        std::printf("Testing BiCGStab\n");
        std::vector<double> x(a.n, 1), b(a.n);
        multiply(a, x, b);
        for (double& value : b) value *= 0.75;
        std::fill(x.begin(), x.end(), 0);
        std::vector<int> diagonal;
        const std::vector<double> lu = ilu0(a, diagonal); // Source excludes ILU0 from timing.
        std::printf("BiCGStab loop:\n");
        const auto start = std::chrono::steady_clock::now();
        const double residual = solve(a, lu, diagonal, b, x, std::atoi(argv[2]), std::atoi(argv[3]));
        const auto end = std::chrono::steady_clock::now();
        const double elapsed = std::chrono::duration<double>(end - start).count();
        std::printf("Total execution time of BiCGStab: %f (s)\n", elapsed);
        std::printf("Final error norm = %e\n", residual);
    } catch (const std::exception& e) {
        std::printf("%s\n", e.what());
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS; // Source has no PASS/FAIL or convergence exit gate.
}
