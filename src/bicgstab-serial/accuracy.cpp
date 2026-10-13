// Dense long-double and raw-Matrix-Market oracles; not a second solve() run.
#define main benchmark_main
#include "main.cpp"
#undef main

static std::vector<long double> dense_solve(std::vector<long double> a,
                                           std::vector<long double> b, int n) {
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        for (int i = k + 1; i < n; ++i)
            if (std::fabs(a[i*n+k]) > std::fabs(a[pivot*n+k])) pivot = i;
        for (int j = k; j < n; ++j) std::swap(a[k*n+j], a[pivot*n+j]);
        std::swap(b[k], b[pivot]);
        if (a[k*n+k] == 0) throw std::runtime_error("Singular dense oracle");
        for (int i = k + 1; i < n; ++i) {
            const long double factor = a[i*n+k] / a[k*n+k];
            for (int j = k; j < n; ++j) a[i*n+j] -= factor * a[k*n+j];
            b[i] -= factor * b[k];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        for (int j = i + 1; j < n; ++j) b[i] -= a[i*n+j] * b[j];
        b[i] /= a[i*n+i];
    }
    return b;
}

static std::vector<long double> dense_product(const std::vector<long double>& a,
                                              const std::vector<long double>& x) {
    const int n = int(x.size());
    std::vector<long double> y(n, 0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) y[i] += a[i*n+j] * x[j];
    return y;
}

static long double dense_dot(const std::vector<long double>& a,
                             const std::vector<long double>& b) {
    long double result = 0;
    for (size_t i = 0; i < a.size(); ++i) result += a[i] * b[i];
    return result;
}

static bool check_dense() {
    // Known six-cycle independent of the MTX parser. Missing chords cause
    // true ILU0 dropping, so this is not an exact-LU one-step shortcut.
    const int n = 6;
    std::vector<long double> dense(n*n, 0);
    for (int i = 0; i < n; ++i) {
        dense[i*n+i] = i + 5;
        dense[i*n+(i+1)%n] = -1;
        dense[((i+1)%n)*n+i] = -1;
    }
    Matrix a; a.n = n; a.rows.push_back(0);
    std::vector<bool> pattern(n*n, false);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) if (dense[i*n+j] != 0) {
            a.cols.push_back(j); a.values.push_back(double(dense[i*n+j]));
            pattern[i*n+j] = true;
        }
        a.rows.push_back(int(a.cols.size()));
    }
    // Independently factor dense storage, explicitly masking every fill.
    std::vector<long double> factor = dense;
    for (int k = 0; k < n; ++k)
        for (int i = k + 1; i < n; ++i) if (pattern[i*n+k]) {
            factor[i*n+k] /= factor[k*n+k];
            for (int j = k + 1; j < n; ++j)
                if (pattern[i*n+j]) factor[i*n+j] -= factor[i*n+k] * factor[k*n+j];
        }
    std::vector<int> diagonal;
    const auto lu = ilu0(a, diagonal);
    for (int i = 0; i < n; ++i)
        for (int p = a.rows[i]; p < a.rows[i+1]; ++p)
            if (std::fabs(lu[p] - factor[i*n+a.cols[p]]) > 1e-13L) return false;
    // Build the actual dense M=L*U; invert it using pivoted Gaussian
    // elimination rather than the port's CSR triangular solver.
    std::vector<long double> preconditioner(n*n, 0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k) {
                const long double l = i == k ? 1 : (i > k ? factor[i*n+k] : 0);
                const long double u = k <= j ? factor[k*n+j] : 0;
                preconditioner[i*n+j] += l * u;
            }
    const std::vector<long double> exact_x = {0.25L, -1.5L, 2.0L, 0.125L, -0.5L, 3.0L};
    const auto exact_b = dense_product(dense, exact_x);
    std::vector<double> b(n), x(n, 0), tmp(n), z(n);
    for (int i = 0; i < n; ++i) b[i] = double(exact_b[i]);
    precondition(a, lu, diagonal, b, tmp, z);
    const auto exact_z = dense_solve(preconditioner, exact_b, n);
    for (int i = 0; i < n; ++i) if (std::fabs(z[i] - exact_z[i]) > 1e-12L) return false;
    const double initial_error = solve(a, lu, diagonal, b, x, 0, 0);
    if (std::fabs(initial_error - std::sqrt(dense_dot(exact_b, exact_b))) > 1e-12L) return false;
    for (double value : x) if (value != 0) return false;

    // Two-step dense oracle preserves the executable's P=R overwrite.
    // This distinguishes it from substituting textbook BiCGStab.
    std::vector<long double> expected_x(n, 0), r = exact_b, v(n, 0);
    long double rho_old = dense_dot(exact_b, exact_b), alpha = 0, omega = 0;
    for (int step = 0; step < 2; ++step) {
        const long double rho = dense_dot(exact_b, r);
        std::vector<long double> p = r;
        if (step) {
            const long double beta = rho / rho_old * alpha / omega;
            for (int i = 0; i < n; ++i) p[i] = r[i] + beta * (r[i] - omega * v[i]);
        }
        rho_old = rho;
        const auto p_aux = dense_solve(preconditioner, p, n);
        v = dense_product(dense, p_aux);
        alpha = rho / dense_dot(exact_b, v);
        std::vector<long double> s(n);
        for (int i = 0; i < n; ++i) {
            expected_x[i] += alpha * p_aux[i];
            s[i] = r[i] - alpha * v[i];
        }
        const auto s_aux = dense_solve(preconditioner, s, n);
        const auto t = dense_product(dense, s_aux);
        omega = dense_dot(t, s) / dense_dot(t, t);
        for (int i = 0; i < n; ++i) {
            expected_x[i] += omega * s_aux[i];
            r[i] = s[i] - omega * t[i];
        }
    }
    solve(a, lu, diagonal, b, x, 2, 0);
    for (int i = 0; i < n; ++i) if (std::fabs(x[i] - expected_x[i]) > 1e-12L) return false;
    std::fill(x.begin(), x.end(), 0);
    const double residual = solve(a, lu, diagonal, b, x, 100, 0);
    const auto direct = dense_solve(dense, exact_b, n);
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(x[i]) || std::fabs(x[i] - direct[i]) > 1e-8L) return false;
    if (!std::isfinite(residual) || residual > 1e-10 * norm(b)) return false;
    std::printf("PASSED dense long-double ILU0, triangular solve, zero/two-step recurrence, arbitrary-RHS direct solution\n");
    return true;
}

static bool check_file(const char* path) {
    const Matrix a = read_matrix(path);
    std::vector<double> x(a.n, 1), b(a.n);
    multiply(a, x, b);
    for (double& value : b) value *= 0.75;
    std::fill(x.begin(), x.end(), 0);
    std::vector<int> diagonal;
    const auto lu = ilu0(a, diagonal);
    const double reported = solve(a, lu, diagonal, b, x, 100, 0);
    // Re-read raw triplets independently, avoiding read_matrix()/multiply()
    // in the expected RHS and residual. Mirror only off-diagonal entries.
    std::ifstream in(path);
    std::string line;
    do { std::getline(in, line); } while (in && (line.empty() || line[0] == '%'));
    int m, n, count;
    std::istringstream(line) >> m >> n >> count;
    std::vector<long double> rowsum(n, 0), ax(n, 0);
    for (int p = 0; p < count; ++p) {
        int i, j; long double value;
        in >> i >> j >> value; --i; --j;
        rowsum[i] += value; ax[i] += value * x[j];
        if (i != j) { rowsum[j] += value; ax[j] += value * x[i]; }
    }
    long double residual_squared = 0, rhs_squared = 0, max_solution_error = 0;
    for (int i = 0; i < n; ++i) {
        const long double rhs = 0.75L * rowsum[i];
        const long double error = rhs - ax[i];
        if (std::fabs(b[i] - rhs) > 1e-12L * std::max(1.0L, std::fabs(rhs))) return false;
        residual_squared += error * error; rhs_squared += rhs * rhs;
        max_solution_error = std::max(max_solution_error, std::fabs(x[i] - 0.75L));
    }
    const long double independent_residual = std::sqrt(residual_squared);
    const long double threshold = 1e-10L * std::sqrt(rhs_squared);
    std::printf("Analytical %s: max |x-0.75|=%Le independent residual=%Le reported=%e threshold=%Le\n",
                path, max_solution_error, independent_residual, reported, threshold);
    if (!std::isfinite(independent_residual) || !std::isfinite(reported) ||
        independent_residual > threshold * 1.01L || max_solution_error > 1e-7L ||
        std::fabs(reported - independent_residual) > 1e-12L * std::max(1.0L, std::sqrt(rhs_squared)))
        return false;
    std::printf("PASSED independent raw-triplet residual and known solution\n");
    return true;
}

int main(int argc, char** argv) {
    try {
        if (!check_dense() || !check_file("smoke-cycle.mtx")) return 1;
        if (argc > 1 && !check_file(argv[1])) return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Accuracy check failed: %s\n", e.what());
        return 1;
    }
}
