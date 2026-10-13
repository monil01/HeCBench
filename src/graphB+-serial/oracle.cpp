// Independent mathematical oracle: distance layers, exhaustive parent choices,
// root-to-node sign potentials, flood-filled positive components, quotient BFS.
// Only input preprocessing and degree/root ordering are shared with the port.
#include "graph.h"
#include <numeric>

// Independently written uint32 hash; ranking is signed, as in CUDA's int hash_me.
static int64_t rankParent(int candidate, int level, int dest, int iter)
{
  const uint32_t seed = uint32_t(iter) + 17;
  uint32_t x = uint32_t((candidate << 2) | ((level & 1) | 2)) ^
               uint32_t(dest) ^ (seed * seed + seed);
  x = (x ^ (x >> 16)) * UINT32_C(73244475);
  x = (x ^ (x >> 16)) * UINT32_C(73244475);
  x ^= x >> 16;
  return x < UINT32_C(2147483648) ? int64_t(x) : int64_t(x) - INT64_C(4294967296);
}

int main(int argc, char** argv)
{
  if (argc != 4) return 1;
  try {
    Graph g = readGraph(argv[1]);
    const int iterations = std::stoi(argv[2]), n = g.nodes;
    if (iterations <= 0) throw std::runtime_error("invalid oracle iteration count");
    std::vector<int> roots(n), nodeCount(n), treeCount(g.edges), negCount(g.edges);
    std::iota(roots.begin(), roots.end(), 0);
    std::partial_sort(roots.begin(), roots.begin() + std::min(n, iterations), roots.end(), [&](int a, int b) {
      return g.nindex[a + 1] - g.nindex[a] > g.nindex[b + 1] - g.nindex[b];
    });
    int minDepth = INT_MAX, maxDepth = 0;
    int64_t sumDepth = 0;
    for (int iter = 0; iter < iterations; ++iter) {
      const int root = roots[iter % n];
      std::vector<int> dist(n, -1), parent(n, -1), potential(n), order(1, root);
      dist[root] = 0;
      for (size_t i = 0; i < order.size(); ++i) {
        const int v = order[i];
        for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) if (dist[g.nlist[j]] < 0) {
          dist[g.nlist[j]] = dist[v] + 1;
          order.push_back(g.nlist[j]);
        }
      }
      if (int(order.size()) != n) throw std::runtime_error("oracle graph disconnected");
      // Source counts the expansion that discovers the last frontier.
      const int depth = *std::max_element(dist.begin(), dist.end());
      minDepth = std::min(minDepth, depth); maxDepth = std::max(maxDepth, depth); sumDepth += depth;
      for (int v : order) if (v != root) {
        int best = -1, parentSign = 0;
        int64_t bestRank = INT64_MIN;
        for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) {
          const int u = g.nlist[j];
          if (dist[u] + 1 != dist[v]) continue;
          const int64_t rank = rankParent(u, dist[u], v, iter);
          if (rank > bestRank || (rank == bestRank && u > best)) {
            best = u; bestRank = rank; parentSign = g.eweight[j] == -1;
          }
        }
        if (best < 0) throw std::runtime_error("oracle parent missing");
        parent[v] = best;
        potential[v] = potential[best] ^ parentSign;
      }
      // Balanced undirected signs = XOR of tree-root potentials. This replaces
      // the port's subtree intervals and explicit fundamental-cycle path walks.
      std::vector<int> component(n, -1), sizes(n, 0), members;
      for (int v = 0; v < n; ++v) if (component[v] < 0) {
        members.assign(1, v); component[v] = v;
        for (size_t k = 0; k < members.size(); ++k) {
          const int u = members[k];
          for (int j = g.nindex[u]; j < g.nindex[u + 1]; ++j) {
            const int w = g.nlist[j];
            if (potential[u] == potential[w] && component[w] < 0) {
              component[w] = v; members.push_back(w);
            }
          }
        }
        sizes[v] = int(members.size());
      }
      int largest = 0;
      for (int v = 1; v < n; ++v) if (sizes[v] >= sizes[largest]) largest = v;
      std::vector<std::vector<int>> quotient(n);
      for (int v = 0; v < n; ++v) for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) {
        const int u = g.nlist[j];
        if (component[v] != component[u]) quotient[component[v]].push_back(component[u]);
        const bool tree = parent[v] == u || parent[u] == v;
        treeCount[j] += tree;
        // Match source's intentionally untouched reverse non-tree copy.
        negCount[j] += (!tree && v > u) ? 1 : (potential[v] ^ potential[u]);
      }
      std::vector<int> hops(n, -1), fifo(1, largest);
      hops[largest] = 0;
      for (size_t k = 0; k < fifo.size(); ++k) for (int u : quotient[fifo[k]]) if (hops[u] < 0) {
        hops[u] = hops[fifo[k]] + 1; fifo.push_back(u);
      }
      for (int v = 0; v < n; ++v) {
        if (hops[component[v]] < 0) throw std::runtime_error("oracle unreachable component");
        nodeCount[v] += hops[component[v]] % 2 == 0;
      }
    }
    FILE* f = fopen(argv[3], "w");
    if (!f) throw std::runtime_error("oracle output open failed");
    fprintf(f, "original node ID, percentage node was in agreeable majority\n");
    for (int v = 0; v < n; ++v) fprintf(f, "%d,%.1f\n", g.origID[v], 100.0 * nodeCount[v] / iterations);
    fprintf(f, "source node ID, destination node ID, percentage edge was in tree, percentage edge was negative\n");
    for (int v = 0; v < n; ++v) for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j)
      if (v < g.nlist[j]) fprintf(f, "%d,%d,%.1f,%.1f\n", g.origID[v], g.origID[g.nlist[j]], 100.0 * treeCount[j] / iterations, 100.0 * negCount[j] / iterations);
    if (fclose(f)) throw std::runtime_error("oracle output write failed");
    if (const char* path = getenv("GRAPHB_RAW_COUNTS")) {
      FILE* raw = fopen(path, "w");
      if (!raw) throw std::runtime_error("oracle raw output open failed");
      for (int v = 0; v < n; ++v) fprintf(raw, "node,%d,%d\n", g.origID[v], nodeCount[v]);
      for (int v = 0; v < n; ++v) for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j)
        if (v < g.nlist[j]) fprintf(raw, "edge,%d,%d,%d,%d\n", g.origID[v], g.origID[g.nlist[j]], treeCount[j], negCount[j]);
      if (fclose(raw)) throw std::runtime_error("oracle raw output write failed");
    }
    printf("number of trees %d\nMin depth of the trees %d\n Max depth of the trees %d\n Avg depth of the trees %.4f\n", iterations, minDepth, maxDepth, double(sumDepth / iterations));
    for (int v = 0; v < std::min(n, 10); ++v)
      printf("%6d: %6d   (%5.1f%%)  %d\n", v, nodeCount[v], 100.0 * nodeCount[v] / iterations, g.origID[v]);
    freeGraph(g);
    return 0;
  } catch (const std::exception& e) { fprintf(stderr, "oracle ERROR: %s\n", e.what()); return 1; }
}
