// Plain single-rank HPL 2.3 reference. See LICENSE.md for upstream terms.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Deck {
    std::string output;
    int device, mapping, swap, swap_threshold, l1, u, equil, align;
    double threshold;
    std::vector<int> sizes, blocks, p, q, pfact, nbmin, ndiv, rfact, bcast, depth;
};

static std::string line(std::ifstream &in) {
    std::string s;
    if (!std::getline(in, s)) throw std::runtime_error("Truncated HPL input deck");
    return s;
}
static int scalar(std::ifstream &in) {
    std::istringstream s(line(in));
    int value;
    if (!(s >> value)) throw std::runtime_error("Invalid HPL input value");
    return value;
}
static std::vector<int> values(std::ifstream &in, int count) {
    if (count < 1 || count > 20) throw std::runtime_error("HPL list count must be 1..20");
    std::istringstream s(line(in));
    std::vector<int> v(count);
    for (int &x : v) if (!(s >> x)) throw std::runtime_error("Truncated HPL value list");
    return v; // Extra values on a line are comments, as in the original deck.
}
static std::vector<int> list(std::ifstream &in) { return values(in, scalar(in)); }
static void range(const std::vector<int> &v, int lo, int hi) {
    for (int x : v) if (x < lo || x > hi) throw std::runtime_error("Illegal HPL parameter");
}
static Deck read_deck(const char *path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(std::string("Cannot open ") + path);
    line(in); line(in);
    Deck d;
    std::istringstream output(line(in));
    if (!(output >> d.output)) throw std::runtime_error("Invalid HPL output name");
    d.device = scalar(in);
    d.sizes = list(in); d.blocks = list(in); d.mapping = scalar(in);
    int grids = scalar(in);
    d.p = values(in, grids); d.q = values(in, grids);
    std::istringstream threshold(line(in));
    if (!(threshold >> d.threshold)) throw std::runtime_error("Invalid HPL threshold");
    d.pfact = list(in); d.nbmin = list(in); d.ndiv = list(in);
    d.rfact = list(in); d.bcast = list(in); d.depth = list(in);
    d.swap = scalar(in); d.swap_threshold = scalar(in);
    d.l1 = scalar(in); d.u = scalar(in); d.equil = scalar(in);
    d.align = scalar(in);
    range(d.sizes, 0, 1000000); range(d.blocks, 1, 1000000);
    range(d.p, 1, 1); range(d.q, 1, 1); // Original run uses mpirun -n 1.
    range(d.pfact, 0, 2); range(d.rfact, 0, 2); range(d.bcast, 0, 5);
    range(d.nbmin, 1, 1000000); range(d.ndiv, 2, 1000000);
    range(d.depth, 0, 20);
    if (d.align < 1 || d.align > 1000000 || d.mapping < 0 || d.mapping > 1 ||
        d.swap < 0 || d.swap > 2 || d.swap_threshold < 0 || d.l1 < 0 || d.l1 > 1 ||
        d.u < 0 || d.u > 1 || d.equil < 0 || d.equil > 1 || !std::isfinite(d.threshold))
        throw std::runtime_error("Illegal HPL scalar parameter");
    return d;
}

// HPL's unsigned 64-bit LCG, represented upstream as two 32-bit words.
// Keep the two-word floating conversion: a single uint64 -> double cast
// would round differently. HPL_xjumpm(1, ...) advances once before output.
static double random_value(uint64_t &state) {
    state = state * ((uint64_t(1481765933) << 32) | uint64_t(1284865837)) + 1;
    uint32_t lo = uint32_t(state), hi = uint32_t(state >> 32);
    return 0.5 - ((double(lo & 65535) + double(lo >> 16) * 65536.0) /
        2147483648.0 * 0.5 + double(hi & 65535) + double(hi >> 16) * 65536.0) /
        2147483648.0 * 0.5;
}
struct Matrix {
    int n, ld;
    std::vector<double> a;
    Matrix(int size, int alignment) : n(size) {
        ld = ((std::max(1, n) - 1) / alignment) * alignment;
        do { ld += alignment; } while ((ld & (ld - 1)) == 0);
        a.resize(size_t(ld) * (size_t(n) + 1));
    }
    double &at(int i, int j) { return a[size_t(j) * ld + i]; }
    double at(int i, int j) const { return a[size_t(j) * ld + i]; }
};
static void generate(Matrix &a) {
    uint64_t state = 100;
    for (int j = 0; j <= a.n; ++j)
        for (int i = 0; i < a.n; ++i) a.at(i,j) = random_value(state);
}
struct Algorithm { int nb, pfact, rfact, nbmin, ndiv; };

// Full row exchanges also apply the panel permutation to the pending RHS,
// trailing columns, and previous L columns. No distributed swap is needed.
static bool pivot_scale(Matrix &a, int k) {
    int pivot = k;
    for (int i = k+1; i < a.n; ++i)
        if (std::abs(a.at(i,k)) > std::abs(a.at(pivot,k))) pivot = i;
    if (a.at(pivot,k) == 0.0) return false;
    if (pivot != k)
        for (int j = 0; j <= a.n; ++j) std::swap(a.at(k,j), a.at(pivot,j));
    double inverse = 1.0 / a.at(k,k);
    for (int i = k+1; i < a.n; ++i) a.at(i,k) *= inverse;
    return true;
}
// B := inv(unit-lower L) B, for rows [begin,end) and columns [c0,c1).
static void lower_solve(Matrix &a, int begin, int end, int c0, int c1) {
    for (int j = c0; j < c1; ++j)
        for (int k = begin; k < end; ++k) {
            double u = a.at(k,j);
            for (int i = k+1; i < end; ++i) a.at(i,j) -= a.at(i,k) * u;
        }
}
// Scalar GEMM Schur complement, including the RHS when c1 == n+1.
static void update(Matrix &a, int r0, int c0, int c1, int k0, int k1, int r1 = -1) {
    if (r1 < 0) r1 = a.n;
    for (int j = c0; j < c1; ++j)
        for (int k = k0; k < k1; ++k) {
            double u = a.at(k,j);
            for (int i = r0; i < r1; ++i) a.at(i,j) -= a.at(i,k) * u;
        }
}
static bool leaf(Matrix &a, int begin, int end, int method) {
    for (int k = begin; k < end; ++k) {
        if (method == 0) { // Left-looking: solve and update the current column.
            lower_solve(a, begin, k, k, k+1);
            update(a, k, k, k+1, begin, k);
        } else if (method == 1) { // Crout: previous U rows already exist.
            update(a, k, k, k+1, begin, k);
        }
        if (!pivot_scale(a, k)) return false;
        if (method == 1) {
            for (int j = k+1; j < end; ++j)
                for (int p = begin; p < k; ++p) a.at(k,j) -= a.at(k,p) * a.at(p,j);
        } else if (method == 2) { // Right-looking rank-one updates.
            update(a, k+1, k+1, end, k, k+1);
        }
    }
    return true;
}
static bool panel(Matrix &a, int begin, int end, const Algorithm &alg) {
    int width = end - begin;
    if (width <= alg.nbmin) return leaf(a, begin, end, alg.pfact);
    int blocks = (width + alg.nbmin - 1) / alg.nbmin;
    int chunk = ((blocks + alg.ndiv - 1) / alg.ndiv) * alg.nbmin;
    for (int k = begin; k < end; k += chunk) {
        int next = std::min(end, k+chunk);
        if (alg.rfact == 0) {
            lower_solve(a, begin, k, k, next);
            update(a, k, k, next, begin, k);
        } else if (alg.rfact == 1) {
            update(a, k, k, next, begin, k);
        }
        if (!panel(a, k, next, alg)) return false;
        if (alg.rfact == 1) update(a, k, next, end, begin, k, next);
        if (alg.rfact != 0) lower_solve(a, k, next, next, end);
        if (alg.rfact == 2) update(a, next, next, end, k, next);
    }
    return true;
}
static bool solve(Matrix &a, const Algorithm &alg, std::vector<double> &x) {
    for (int k = 0; k < a.n; k += alg.nb) {
        int end = std::min(a.n, k+alg.nb);
        if (!panel(a, k, end, alg)) return false;
        lower_solve(a, k, end, end, a.n+1);
        update(a, end, end, a.n+1, k, end);
    }
    x.resize(a.n);
    for (int i = a.n-1; i >= 0; --i) {
        double sum = a.at(i,a.n);
        for (int j = i+1; j < a.n; ++j) sum -= a.at(i,j) * x[j];
        x[i] = sum / a.at(i,i);
    }
    return true;
}

struct Residual { double scaled, raw, anorm1, anormi, xnorm1, xnormi, bnormi; };
static Residual residual(Matrix &a, const std::vector<double> &x) {
    // Regenerate exactly as HPL_pdtest, after the timed solve.
    generate(a);
    Residual r{};
    std::vector<double> rows(a.n, 0.0), b(a.n);
    for (int i = 0; i < a.n; ++i) {
        b[i] = a.at(i,a.n);
        r.bnormi = std::max(r.bnormi, std::abs(b[i]));
        r.xnorm1 += std::abs(x[i]); r.xnormi = std::max(r.xnormi, std::abs(x[i]));
    }
    for (int j = 0; j < a.n; ++j) {
        double col = 0;
        for (int i = 0; i < a.n; ++i) {
            double v = a.at(i,j);
            col += std::abs(v); rows[i] += std::abs(v);
            b[i] -= v * x[j];
        }
        r.anorm1 = std::max(r.anorm1, col);
    }
    for (int i = 0; i < a.n; ++i) {
        r.anormi = std::max(r.anormi, rows[i]); r.raw = std::max(r.raw, std::abs(b[i]));
    }
    // HPL_dlamch(HPL_MACH_EPS) is 2^-53 for round-to-nearest binary64.
    r.scaled = a.n ? r.raw / ((std::numeric_limits<double>::epsilon()/2) *
        (r.anormi*r.xnormi+r.bnormi) * a.n) : 0;
    for (double v : x) if (!std::isfinite(v)) r.scaled = INFINITY;
    return r;
}

// Independent long-double Householder QR oracle; no LU/pivot/panel helpers.
static std::vector<long double> qr_reference(const Matrix &a) {
    int n = a.n;
    std::vector<long double> q(size_t(n)*(n+1)), v(n), x(n);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= n; ++j) q[size_t(i)*(n+1)+j] = a.at(i,j);
    for (int k = 0; k < n; ++k) {
        long double norm = 0;
        for (int i = k; i < n; ++i) norm = std::hypot(norm, q[size_t(i)*(n+1)+k]);
        long double alpha = -std::copysign(norm, q[size_t(k)*(n+1)+k]);
        for (int i = k; i < n; ++i) v[i] = q[size_t(i)*(n+1)+k];
        v[k] -= alpha;
        long double vv = 0;
        for (int i = k; i < n; ++i) vv += v[i]*v[i];
        if (vv == 0) throw std::runtime_error("Singular QR oracle input");
        for (int j = k; j <= n; ++j) {
            long double dot = 0;
            for (int i = k; i < n; ++i) dot += v[i]*q[size_t(i)*(n+1)+j];
            for (int i = k; i < n; ++i) q[size_t(i)*(n+1)+j] -= (2*dot/vv)*v[i];
        }
    }
    for (int i = n-1; i >= 0; --i) {
        long double b = q[size_t(i)*(n+1)+n];
        for (int j = i+1; j < n; ++j) b -= q[size_t(i)*(n+1)+j]*x[j];
        x[i] = b / q[size_t(i)*(n+1)+i];
    }
    return x;
}
static int self_test() {
    int cases = 0; double worst = 0;
    for (int n : {1,2,3,9,17,32,65}) {
        Matrix original(n,8); generate(original);
        auto expected = qr_reference(original);
        for (int pf = 0; pf < 3; ++pf) for (int rf = 0; rf < 3; ++rf)
            for (int nb : {1,7,16,80}) for (int nbmin : {1,2,8}) for (int div : {2,3}) {
                Matrix a = original; std::vector<double> x;
                if (!solve(a, {nb,pf,rf,nbmin,div}, x)) throw std::runtime_error("LU unexpectedly singular");
                for (int i = 0; i < n; ++i) {
                    double error = double(std::abs(x[i]-expected[i]) / std::max(1.0L,std::abs(expected[i])));
                    worst = std::max(worst, error);
                    if (!std::isfinite(error) || error > 1e-3) {
                        std::fprintf(stderr,"QR mismatch n=%d pf=%d rf=%d nb=%d nbmin=%d div=%d i=%d actual=%.17g expected=%.17Lg\n",n,pf,rf,nb,nbmin,div,i,x[i],expected[i]);
                        throw std::runtime_error("QR accuracy FAIL");
                    }
                }
                auto r = residual(a,x);
                if (!(r.scaled < 16)) throw std::runtime_error("HPL residual FAILED");
                ++cases;
            }
    }
    // Force a zero first pivot and an off-diagonal row exchange.
    Matrix forced(3,8);
    const double coefficients[3][3] = {{0,2,1},{3,1,-1},{1,-1,4}};
    const double known[3] = {1,-2,3};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) { forced.at(i,j) = coefficients[i][j]; forced.at(i,3) += coefficients[i][j]*known[j]; }
    }
    for (int pf = 0; pf < 3; ++pf) for (int rf = 0; rf < 3; ++rf) {
        Matrix a = forced; std::vector<double> x;
        if (!solve(a,{2,pf,rf,1,2},x)) throw std::runtime_error("Forced pivot FAIL");
        for (int i = 0; i < 3; ++i) if (std::abs(x[i]-known[i]) > 1e-3*std::max(1.0,std::abs(known[i])))
            throw std::runtime_error("Known-solution FAIL");
    }
    Matrix singular(3,8); std::vector<double> x;
    if (solve(singular,{2,0,0,1,2},x)) throw std::runtime_error("Singular detection FAIL");
    Matrix empty(0,8);
    if (!solve(empty,{2,0,0,1,2},x) || residual(empty,x).scaled != 0) throw std::runtime_error("N=0 FAIL");
    std::printf("Independent Householder QR: %d HPL cases PASSED; max relative error %.9e\n", cases, worst);
    std::puts("Known solution, forced pivot, singular and empty cases PASSED");
    return 0;
}

static int run(const Deck &d) {
    FILE *out = d.device == 6 ? stdout : d.device == 7 ? stderr : std::fopen(d.output.c_str(),"w");
    if (!out) throw std::runtime_error("Cannot open HPL output file");
    std::setvbuf(out,nullptr,_IOLBF,0);
    int pass = 0, fail = 0, skip = 0;
    const char fact[] = {'L','C','R'};
    std::fprintf(out,"HPLinpack 2.3 serial CPU benchmark\nThis product includes software developed at the University of Tennessee, Knoxville, Innovative Computing Laboratory.\n");
    std::fprintf(out,"N:"); for (int n : d.sizes) std::fprintf(out," %d",n);
    std::fprintf(out,"\nNB:"); for (int nb : d.blocks) std::fprintf(out," %d",nb);
    std::fprintf(out,"\nRelative machine precision (eps) = %.16e\nResidual threshold = %.1f\n",std::numeric_limits<double>::epsilon()/2,d.threshold);
    for (size_t grid = 0; grid < d.p.size(); ++grid)
      for (int n : d.sizes) for (int nb : d.blocks) for (int depth : d.depth)
       for (int bcast : d.bcast) for (int rf : d.rfact) for (int pf : d.pfact)
        for (int nbmin : d.nbmin) for (int div : d.ndiv) {
            Matrix a(n,d.align); generate(a); std::vector<double> x;
            std::time_t start_time = std::time(nullptr);
            auto start = std::chrono::steady_clock::now();
            bool success = solve(a,{nb,pf,rf,nbmin,div},x);
            double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            std::time_t end_time = std::time(nullptr);
            double gflops = double(n)*n*(2.0/3.0*n+1.5)/(seconds*1e9);
            std::fprintf(out,"================================================================================\nT/V                N    NB     P     Q               Time                 Gflops\n--------------------------------------------------------------------------------\n");
            std::fprintf(out,"W%c%d%c%c%d%c%d%12d %5d %5d %5d %18.2f    %19.4e\n",
                d.mapping ? 'C' : 'R',depth,char('0'+bcast),fact[rf],div,fact[pf],nbmin,n,nb,d.p[grid],d.q[grid],seconds,gflops);
            std::fprintf(out,"HPL_pdgesv() start time %s\n",std::ctime(&start_time));
            std::fprintf(out,"HPL_pdgesv() end time   %s\n",std::ctime(&end_time));
            if (d.threshold <= 0) { ++pass; continue; }
            if (!success) { ++skip; std::fprintf(out,"HPL_pdtest: singular matrix; skip\n"); continue; }
            auto r = residual(a,x);
            bool ok = r.scaled < d.threshold;
            if (ok) ++pass; else ++fail;
            std::fprintf(out,"--------------------------------------------------------------------------------\n||Ax-b||_oo/(eps*(||A||_oo*||x||_oo+||b||_oo)*N)= %16.8e ...... %s\n",r.scaled,ok ? "PASSED" : "FAILED");
            if (!ok) std::fprintf(out,"||Ax-b||_oo  . . . . . . . . . . . . . . . . . = %18.6f\n||A||_oo . . . . . . . . . . . . . . . . . . . = %18.6f\n||A||_1  . . . . . . . . . . . . . . . . . . . = %18.6f\n||x||_oo . . . . . . . . . . . . . . . . . . . = %18.6f\n||x||_1  . . . . . . . . . . . . . . . . . . . = %18.6f\n||b||_oo . . . . . . . . . . . . . . . . . . . = %18.6f\n",r.raw,r.anormi,r.anorm1,r.xnormi,r.xnorm1,r.bnormi);
        }
    std::fprintf(out,"================================================================================\n\nFinished %6d tests with the following results:\n",pass+fail+skip);
    if (d.threshold > 0) std::fprintf(out,"         %6d tests completed and passed residual checks,\n         %6d tests completed and failed residual checks,\n         %6d tests skipped because of illegal input values.\n",pass,fail,skip);
    else std::fprintf(out,"         %6d tests completed without checking.\n",pass);
    if (out != stdout && out != stderr) std::fclose(out);
    return fail || skip ? 1 : 0;
}
int main(int argc, char **argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") return self_test();
        if (argc > 2) throw std::runtime_error("Usage: main [HPL.dat | --self-test]");
        return run(read_deck(argc == 2 ? argv[1] : "HPL.dat"));
    } catch (const std::exception &e) {
        std::fprintf(stderr,"HPL serial FAILED: %s\n",e.what()); return 1;
    }
}
