// Independent oracles: simplicial elimination, pivoted dense determinant,
// long-double raw moments, and finite-interval Simpson quadrature.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <vector>
#include <algorithm>
#include <cassert>
#include <sstream>

using Matrix = std::vector<std::vector<long double>>;
static int checks = 0;
static void near(long double actual, long double expected) {
  ++checks;
  if (!std::isfinite(actual) || !std::isfinite(expected) ||
      fabsl(actual - expected) > 1e-3L * std::max(1.0L, fabsl(expected))) {
    fprintf(stderr, "FAIL check %d: %.12Lf expected %.12Lf\n", checks, actual, expected);
    exit(1);
  }
}

// Chordal iff every induced remainder has a simplicial vertex. This does
// not use the benchmark's clique-tree construction or edge-move criteria.
static bool eliminate(const Matrix &edges, std::vector<int> &order) {
  int p = edges.size();
  std::vector<bool> live(p, true);
  order.clear();
  for (int step = 0; step < p; ++step) {
    int chosen = -1;
    for (int v = 0; v < p && chosen < 0; ++v) if (live[v]) {
      bool simple = true;
      for (int a = 0; a < p; ++a) if (live[a] && edges[v][a])
        for (int b = a + 1; b < p; ++b)
          if (live[b] && edges[v][b] && !edges[a][b]) simple = false;
      if (simple) chosen = v;
    }
    if (chosen < 0) return false;
    live[chosen] = false;
    order.push_back(chosen);
  }
  return true;
}

static long double determinant(Matrix a) {
  long double result = 1;
  for (size_t k = 0; k < a.size(); ++k) {
    size_t pivot = k;
    for (size_t j = k + 1; j < a.size(); ++j)
      if (fabsl(a[j][k]) > fabsl(a[pivot][k])) pivot = j;
    if (pivot != k) { std::swap(a[pivot], a[k]); result = -result; }
    result *= a[k][k];
    for (size_t i = k + 1; i < a.size(); ++i) {
      long double factor = a[i][k] / a[k][k];
      for (size_t j = k + 1; j < a.size(); ++j) a[i][j] -= factor * a[k][j];
    }
  }
  return result;
}

static long double normalizer(int delta, const Matrix &d, const std::vector<int> &set) {
  int p = set.size();
  Matrix sub(p, std::vector<long double>(p));
  for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) sub[i][j] = d[set[i]][set[j]];
  long double a = (delta + p - 1) / 2.0L;
  long double result = -a * logl(determinant(sub)) + p * a * logl(2.0L)
                    + p * (p - 1) * logl(acosl(-1.0L)) / 4;
  for (int j = 0; j < p; ++j) result += lgammal(a - j / 2.0L);
  return result;
}

// Factorize along a perfect elimination ordering instead of the source's
// maximal cliques and junction-tree separators.
static long double graph_ratio(const Matrix &edges, const Matrix &d, int count) {
  std::vector<int> order;
  assert(eliminate(edges, order));
  int p = edges.size();
  Matrix identity(p, std::vector<long double>(p));
  for (int j = 0; j < p; ++j) identity[j][j] = 1;
  long double result = 0;
  for (int i = 0; i < p; ++i) {
    std::vector<int> set;
    for (int j = i + 1; j < p; ++j) if (edges[order[i]][order[j]]) set.push_back(order[j]);
    result -= normalizer(3 + count, d, set) - normalizer(3, identity, set);
    set.push_back(order[i]);
    result += normalizer(3 + count, d, set) - normalizer(3, identity, set);
  }
  return result;
}

static long double integral(int n, int m, int k) {
  // beta=(t/(1-t))^2 removes the square-root singularity at zero.
  const int intervals = 20000;
  long double sum = 0;
  for (int i = 1; i < intervals; ++i) {
    long double t = (long double)i / intervals;
    long double beta = t * t / ((1 - t) * (1 - t)), s = 0;
    for (int j = 1; j < m; ++j) s += j / ((beta + j) * (beta + j));
    long double value = expl(lgammal(beta) - lgammal(beta + n) + lgammal(n + 1.0L)
                         + (k - 0.5L) * logl(beta)) * sqrtl(s) * 2 * t / powl(1 - t, 3);
    sum += (i % 2 ? 4 : 2) * value;
  }
  // For k=1 the transformed integrand has a finite nonzero left limit.
  if (k == 1) {
    long double harmonic = 0;
    for (int j = 1; j < m; ++j) harmonic += 1.0L / j;
    sum += 2 * n * sqrtl(harmonic);
  }
  return sum / (3 * intervals);
}

static long double marginal(const std::vector<Real> &x, int n, int dim,
                            const std::vector<myInt> &xi, int l, const Matrix &edges) {
  Matrix post(dim, std::vector<long double>(dim));
  std::vector<long double> sum(dim);
  int count = 0;
  for (int row = 0; row < n; ++row) if (xi[row] == l) {
    ++count;
    for (int i = 0; i < dim; ++i) {
      sum[i] += x[row * dim + i];
      for (int j = 0; j < dim; ++j) post[i][j] += (long double)x[row * dim + i] * x[row * dim + j];
    }
  }
  if (!count) return 0;
  for (int i = 0; i < dim; ++i) for (int j = 0; j < dim; ++j)
    post[i][j] += (i == j) - sum[i] * sum[j] / (count + (long double)(Real)N0);
  return graph_ratio(edges, post, count) - count * dim / 2.0L * logl(2 * acosl(-1.0L))
       + dim / 2.0L * logl((long double)(Real)N0 / (count + (long double)(Real)N0));
}

int main() {
  gsl_rng_env_setup();
  rnd = gsl_rng_alloc(gsl_rng_default);
  gsl_rng_set(rnd, RANDOMSEED);
  w = gsl_integration_workspace_alloc(GSL_INTEGRATION_GRIDSIZE);
  const int p = 5, ee = p * (p - 1) / 2;
  Matrix d(p, std::vector<long double>(p));
  Real packed[p * (p + 1) / 2], prior[p * (p + 1) / 2] = {};
  for (int i = 0; i < p; ++i) for (int j = 0; j <= i; ++j) {
    d[i][j] = d[j][i] = i == j ? 3.0L + i : 0.125L;
    packed[i * (i + 1) / 2 + j] = d[i][j];
    prior[i * (i + 1) / 2 + j] = i == j;
  }
  int chordal = 0, moves = 0;
  for (int mask = 0; mask < (1 << ee); ++mask) {
    Matrix edges(p, std::vector<long double>(p));
    int bit = 0;
    for (int i = 0; i < p; ++i) for (int j = i + 1; j < p; ++j, ++bit)
      edges[i][j] = edges[j][i] = (mask >> bit) & 1;
    std::vector<int> order;
    if (!eliminate(edges, order)) continue;
    ++chordal;
    Graph g;
    g.InitGraph(p);
    for (int i = 0; i < p; ++i) for (int j = 0; j < p; ++j) g.Edge[i][j] = edges[i][j];
    g.GenerateAllCliques();
    Real score = j_g_decomposable(&g, prior, packed, 3, 7, false);
    near(score, graph_ratio(edges, d, 7));
    for (int i = 0; i < p; ++i) for (int j = i + 1; j < p; ++j) {
      Matrix changed = edges;
      changed[i][j] = changed[j][i] = !edges[i][j];
      bool expected = eliminate(changed, order);
      int which = edges[i][j] ? g.CanDeleteEdge(i, j) : -1;
      bool actual = edges[i][j] ? which >= 0 : g.CanAddEdge(i, j);
      near(actual, expected);
      if (actual) {
        Real proposed = edges[i][j] ? g.ScoreDeleteEdge(i, j, which, prior, packed, 3, 7, score, 0)
                                   : g.ScoreAddEdge(i, j, prior, packed, 3, 7, score, 0);
        near(proposed, graph_ratio(changed, d, 7));
        ++moves;
      }
    }
  }
  // Check real dataset cluster marginals against dense raw-moment statistics.
  std::ifstream data("DATA/f9_n150_p50.txt"), init("DATA/f9_n150_p50_init1.txt");
  int n, dim;
  data >> n >> dim;
  assert(data && init && n == 150 && dim == 50);
  std::vector<Real> x(n * dim);
  for (Real &value : x) data >> value;
  DPmixGGM state(x.data(), 2, n, dim, 0.1, init);
  std::vector<myInt> initialXi(state.xi, state.xi + n);
  for (int l = 0; l < state.L; ++l) {
    Matrix edges(dim, std::vector<long double>(dim));
    for (int i = 0; i < dim; ++i) for (int j = 0; j < dim; ++j) {
      edges[i][j] = state.graphlist[l]->Edge[i][j];
    }
    near(state.pll[l], marginal(x, n, dim, initialXi, l, edges));
  }
  for (int k = 1; k <= 5; ++k) near(state.lA(12, 12, k), logl(integral(12, 12, k)));
  for (int l = 0; l <= state.L; ++l) {
    std::vector<myInt> excluded = initialXi, included;
    excluded[0] = -1;
    included = excluded;
    included[0] = l;
    int count = 0;
    for (myInt label : excluded) if (label == l) ++count;
    LPGraph graph = state.graphlist[l < state.L ? l : 0];
    Matrix edges(dim, std::vector<long double>(dim));
    for (int i = 0; i < dim; ++i) for (int j = 0; j < dim; ++j) edges[i][j] = graph->Edge[i][j];
    long double coefficient = l == state.L
      ? logl(integral(n, n, state.L + 1)) - logl(integral(n - 1, n, state.L))
      : logl(count) + logl(integral(n, n, state.L)) - logl(integral(n - 1, n, state.L));
    long double expected = coefficient + marginal(x, n, dim, included, l, edges)
                         - marginal(x, n, dim, excluded, l, edges);
    near(state.predictiveDistribution(0, l, excluded.data(), graph), expected);
  }
  // Independently rescore the actual final standard model, including its
  // Jeffreys partition prior. Do not invoke the search in this verifier.
  std::ifstream models("RES/f9_n150_p50_modes_CPU.txt");
  assert(models && "Run the standard benchmark before make check");
  std::string line;
  std::getline(models, line);
  int modelCount = 0;
  while (std::getline(models, line)) {
    std::istringstream row(line);
    int clusters;
    long double recorded;
    row >> clusters >> recorded;
    assert(clusters > 0 && clusters <= MAXL);
    std::vector<myInt> xi(n);
    std::vector<int> counts(clusters);
    for (myInt &label : xi) {
      row >> label;
      assert(label >= 0 && label < clusters);
      ++counts[label];
    }
    long double expected = 0;
    int effective = 0;
    for (int l = 0; l < clusters; ++l) {
      Matrix edges(dim, std::vector<long double>(dim));
      for (int i = 0; i < dim; ++i) for (int j = i + 1; j < dim; ++j) {
        int edge;
        row >> edge;
        assert(row && (edge == 0 || edge == 1));
        edges[i][j] = edges[j][i] = edge;
      }
      expected += marginal(x, n, dim, xi, l, edges);
      if (counts[l]) { expected += lgammal(counts[l]); ++effective; }
    }
    expected += logl(integral(n, n, effective));
    near(recorded, expected);
    printf("Final model %d: recorded %.6Lf independent %.6Lf\n", ++modelCount, recorded, expected);
  }
  assert(modelCount == 1);
  gsl_rng_free(rnd);
  gsl_integration_workspace_free(w);
  printf("PASS independent accuracy: %d checks, %d chordal graphs, %d legal edge scores, standard-data marginals, Jeffreys integrals and final model\n", checks, chordal, moves);
}
