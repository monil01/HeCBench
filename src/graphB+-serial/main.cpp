// Serial adaptation of Alabandi and Burtscher's graphB+; see LICENSE.
#include "graph.h"
#include <chrono>
#include <cerrno>
#include <cstring>
#include <numeric>

struct Edge {
  int node, beg = 0, end, tree = 0, negative = 0;
};

static void require(bool ok, const char* message)
{
  if (!ok) throw std::runtime_error(message);
}

// Match the source's conversion from unsigned hash to signed int explicitly.
static int signedHash(uint32_t value)
{
  const uint32_t h = hash(value);
  return h <= uint32_t(INT_MAX) ? int(h) : int(int64_t(h) - (int64_t(1) << 32));
}

// Scalar simulation of the source's warp partition. Edge metadata and counters
// travel with each edge. This preserves CSV row ordering, including degree >32.
static void partitionChildren(std::vector<Edge>& edge, int beg, int end,
                              int node, int par, const std::vector<int>& parent)
{
  auto child = [&](const Edge& e) {
    const int n = e.node >> 1;
    return n != par && (parent[n] >> 2) == node;
  };
  Edge lane[32];
  if (end - beg <= 32) {
    for (int i = 0; i < end - beg; ++i) lane[i] = edge[beg + i];
    int left = beg, right = end - 1;
    for (int i = 0; i < end - beg; ++i) {
      if (child(lane[i])) edge[left++] = lane[i];
      else edge[right--] = lane[i];
    }
    return;
  }
  // 0 = empty, 1 = unread classification, 2 = child, 3 = other.
  int state[32];
  for (int i = 0; i < 32; ++i) { lane[i] = edge[beg + i]; state[i] = 1; }
  int left = beg, right = end - 1, read = beg + 32;
  bool active;
  do {
    for (int i = 0; i < 32; ++i)
      if (state[i] == 1) state[i] = child(lane[i]) ? 2 : 3;
    int count = 0;
    for (int i = 0; i < 32; ++i) if (state[i] == 2) {
      const int pos = left + count++;
      Edge old = edge[pos];
      edge[pos] = lane[i];
      if (pos >= read) lane[i] = old;
      state[i] = pos < read ? 0 : 1;
    }
    left += count;
    read = std::max(read, left);
    count = 0;
    for (int i = 0; i < 32; ++i) if (state[i] == 3) {
      const int pos = right - count++;
      Edge old = edge[pos];
      edge[pos] = lane[i];
      if (pos >= read) lane[i] = old;
      state[i] = pos < read ? 0 : 1;
    }
    right -= count;
    if (read <= right) {
      count = 0;
      for (int i = 0; i < 32; ++i) if (state[i] == 0) {
        const int pos = read + count++;
        if (pos <= right) { lane[i] = edge[pos]; state[i] = 1; }
      }
      read += count;
    }
    active = false;
    for (int i = 0; i < 32; ++i) active |= state[i] == 1;
  } while (active);
}

struct Workspace {
  std::vector<int> parent, queue, label, border;
  std::vector<unsigned char> minus;
  std::vector<std::pair<int, int>> work;
  explicit Workspace(const Graph& g): parent(g.nodes), queue(g.nodes), label(g.nodes), minus(g.edges) {
    border.reserve(g.nodes + 2);
    work.reserve(g.edges);
  }
};

static int iteration(const Graph& g, std::vector<Edge>& edge, int root, int iter,
                     std::vector<int>& inCC, Workspace& ws)
{
  const int nodes = g.nodes;
  auto& parent = ws.parent; auto& queue = ws.queue;
  auto& label = ws.label; auto& border = ws.border; auto& minus = ws.minus;
  std::fill(parent.begin(), parent.end(), -1);
  std::fill(label.begin(), label.end(), 1);
  std::fill(minus.begin(), minus.end(), 1);
  border.clear();
  for (Edge& e : edge) e.node &= ~1;
  parent[root] = INT_MAX & ~3;
  queue[0] = root;
  int tail = 1, level = 0;
  border.push_back(0); border.push_back(1);
  const uint32_t seed = uint32_t(iter) + 17;
  const uint32_t seed2 = seed * seed + seed;
  while (border[level + 1] < nodes) {
    const int bit = (level & 1) | 2;
    // Clear flags for the entire frontier before choosing next-level parents.
    for (int i = border[level]; i < border[level + 1]; ++i) parent[queue[i]] &= ~3;
    for (int i = border[level]; i < border[level + 1]; ++i) {
      const int node = queue[i], me = (node << 2) | bit;
      for (int j = g.nindex[node + 1] - 1; j >= g.nindex[node]; --j) {
        const int neighbor = edge[j].node >> 1;
        const uint32_t seed3 = uint32_t(neighbor) ^ seed2;
        const int val = parent[neighbor];
        const int hv = signedHash(uint32_t(val) ^ seed3);
        const int hm = signedHash(uint32_t(me) ^ seed3);
        if (val < 0 || ((val & 3) == bit && (hv < hm || (hv == hm && val < me)))) {
          parent[neighbor] = me;
          if (val < 0) queue[tail++] = neighbor;
        }
      }
    }
    require(tail > border[level + 1], "spanning tree did not reach connected graph");
    border.push_back(tail); ++level;
  }
#ifdef VERIFY
  require(tail == nodes, "tail mismatch");
  for (int p : parent) require(p >= 0, "found unvisited node");
#endif
  const int levels = level + 1;
  for (int l = levels - 1; l > 0; --l)
    for (int i = border[l]; i < border[l + 1]; ++i)
      label[parent[queue[i]] >> 2] += label[queue[i]];
#ifdef VERIFY
  require(label[root] == nodes, "root count mismatch");
#endif
  label[root] = 0;
  for (int l = 0; l < levels; ++l) {
    for (int i = border[l]; i < border[l + 1]; ++i) {
      const int node = queue[i], par = parent[node] >> 2;
      const int beg = g.nindex[node], end = g.nindex[node + 1];
      const int nodelabel = label[node];
      int lbl = (nodelabel >> 1) + 1;
      for (int j = beg; j < end; ++j) {
        const int neighbor = edge[j].node >> 1;
        if (neighbor != par && (parent[neighbor] >> 2) == node) {
          const int size = label[neighbor];
          label[neighbor] = lbl << 1;
          edge[j].beg = lbl << 1;
          lbl += size;
          edge[j].end = (edge[j].end & 1) | ((lbl - 1) << 1);
          edge[j].node |= 1;
        }
      }
      partitionChildren(edge, beg, end, node, par, parent);
      int paredge = -1, pos = -1;
      for (int j = beg; j < end; ++j) {
        const int n = edge[j].node >> 1;
        if (n == par) paredge = j;
        if (pos < 0 && (parent[n] >> 2) != node) pos = j;
      }
      if (paredge >= 0) {
        edge[paredge].beg = nodelabel | 1;
        edge[paredge].end = (edge[paredge].end & 1) | ((lbl - 1) << 1);
        edge[paredge].node |= 1;
        if (paredge != beg) {
          require(pos >= 0, "missing nonchild position");
          if (paredge != pos) { std::swap(edge[pos], edge[paredge]); paredge = pos; }
          if (paredge != beg) std::swap(edge[beg], edge[paredge]);
        }
      }
#ifdef VERIFY
      if (node == root) require(lbl == nodes, "tree label mismatch");
      bool nonTree = false;
      for (int j = beg; j < end; ++j) {
        if (!(edge[j].node & 1)) nonTree = true;
        require(!(nonTree && (edge[j].node & 1)), "tree edges not moved to front");
      }
#endif
    }
  }
  for (int j = 0; j < g.edges; ++j) {
    edge[j].tree += edge[j].node & 1;
    if (edge[j].node & 1) minus[j] = edge[j].end & 1;
  }
  // Fundamental cycle balancing: walk subtree ranges to find the tree path.
  for (int v = 0; v < nodes; ++v) {
    const int target0 = label[v], target1 = target0 | 1;
    for (int j = g.nindex[v + 1] - 1; j >= g.nindex[v] && !(edge[j].node & 1); --j) {
      int curr = edge[j].node >> 1;
      if (curr <= v) continue; // reverse non-tree copy intentionally stays minus
      int parity = 0, steps = 0;
      while (label[curr] != target0) {
        int k = g.nindex[curr];
        while (k < g.nindex[curr + 1] &&
               ((edge[k].beg & 1) == (edge[k].beg <= target1 && target0 <= edge[k].end))) ++k;
        require(k < g.nindex[curr + 1] && (edge[k].node & 1), "could not find tree path");
        parity ^= edge[k].end & 1;
        curr = edge[k].node >> 1;
        require(++steps < nodes, "tree path contains cycle");
      }
      minus[j] = parity;
    }
  }
  std::iota(label.begin(), label.end(), 0);
  std::fill(queue.begin(), queue.end(), 0);
  for (int v = 0; v < nodes; ++v) for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) {
    if (minus[j]) ++edge[j].negative;
    else {
      const int a = representative(v, label.data());
      const int b = representative(edge[j].node >> 1, label.data());
      if (a != b) label[std::max(a, b)] = std::min(a, b);
    }
  }
  for (int v = 0; v < nodes; ++v) { label[v] = representative(v, label.data()); ++queue[label[v]]; }
  int hi = 0;
  for (int v = 1; v < nodes; ++v) if (queue[v] >= queue[hi]) hi = v;
  auto& work = ws.work;
  work.clear();
  for (int v = 0; v < nodes; ++v) {
    if (label[v] == v) queue[v] = v == hi ? 0 : INT_MAX - 1;
    for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) {
      const int n = edge[j].node >> 1;
      if (label[v] < label[n]) work.emplace_back(label[v], label[n]);
    }
  }
  bool changed;
  do {
    changed = false;
    for (int sweep = 0; sweep < 3; ++sweep) for (const auto& w : work) {
      const int dv = queue[w.first], dn = queue[w.second];
      if (dv + 1 < dn) { queue[w.second] = dv + 1; changed = true; }
      else if (dn + 1 < dv) { queue[w.first] = dn + 1; changed = true; }
    }
  } while (changed);
  for (int v = 0; v < nodes; ++v) {
    require(queue[label[v]] != INT_MAX - 1, "unreachable balanced component");
    inCC[v] += (queue[label[v]] % 2) ^ 1;
  }
  return level;
}

int main(int argc, char** argv)
{
  printf("graphB+ balancing code for signed social network graphs (%s)\n", __FILE__);
  printf("Copyright 2021 Texas State University\n");
  if (argc != 4) { printf("USAGE: %s input_file_name iteration_count output_file_name\n", argv[0]); return 1; }
  try {
    char* end;
    errno = 0;
    const long count = strtol(argv[2], &end, 10);
    require(!errno && *argv[2] && !*end && count > 0 && count <= INT_MAX - 17, "iteration_count must be a positive representable integer");
    const int iterations = int(count);
#ifdef VERIFY
    printf("verification is on\n");
#else
    printf("verification is off\n");
#endif
    printf("input: %s\n", argv[1]);
    Graph g = readGraph(argv[1]);
    printf("nodes: %d\nedges: %d\n", g.nodes, g.edges);
    std::vector<Edge> edge;
    for (int j = 0; j < g.edges; ++j) edge.push_back({g.nlist[j] << 1, 0, g.eweight[j] == -1 ? 1 : 0, 0, 0});
    std::vector<int> root(g.nodes), inCC(g.nodes, 0);
    std::iota(root.begin(), root.end(), 0);
    std::partial_sort(root.begin(), root.begin() + std::min(iterations, g.nodes), root.end(), [&](int a, int b) {
      return g.nindex[a + 1] - g.nindex[a] > g.nindex[b + 1] - g.nindex[b];
    });
    int minDepth = INT_MAX, maxDepth = INT_MIN;
    int64_t sumDepth = 0;
    Workspace ws(g);
    const auto start = std::chrono::steady_clock::now();
    for (int iter = 0; iter < iterations; ++iter) {
      const int depth = iteration(g, edge, root[iter % g.nodes], iter, inCC, ws);
      minDepth = std::min(minDepth, depth); maxDepth = std::max(maxDepth, depth); sumDepth += depth;
    }
    const float runtime = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    printf("Total graphB+ runtime:    %.6f s\n", runtime);
    printf("number of trees %d\n", iterations);
    // The original performs integer division before converting to double.
    printf("Min depth of the trees %d\n Max depth of the trees %d\n Avg depth of the trees %.4f\n", minDepth, maxDepth, double(sumDepth / iterations));
    for (int i = 0; i < std::min(10, g.nodes); ++i)
      printf("%6d: %6d   (%5.1f%%)  %d\n", i, inCC[i], 100.0 * inCC[i] / iterations, g.origID[i]);
    FILE* f = fopen(argv[3], "wt");
    require(f != nullptr, "could not open output file");
    fprintf(f, "original node ID, percentage node was in agreeable majority\n");
    for (int i = 0; i < g.nodes; ++i) fprintf(f, "%d,%.1f\n", g.origID[i], 100.0 * inCC[i] / iterations);
    fprintf(f, "source node ID, destination node ID, percentage edge was in tree, percentage edge was negative\n");
    for (int v = 0; v < g.nodes; ++v) for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) {
      const int n = edge[j].node >> 1;
      if (v < n) fprintf(f, "%d,%d,%.1f,%.1f\n", g.origID[v], g.origID[n], 100.0 * edge[j].tree / iterations, 100.0 * edge[j].negative / iterations);
    }
    const bool writeOK = !ferror(f);
    const int closeResult = fclose(f);
    require(writeOK && closeResult == 0, "could not write output file");
    // Optional verification artifact; original positional CLI/stdout unchanged.
    if (const char* path = getenv("GRAPHB_RAW_COUNTS")) {
      FILE* raw = fopen(path, "wt");
      require(raw != nullptr, "could not open raw counts file");
      for (int v = 0; v < g.nodes; ++v) fprintf(raw, "node,%d,%d\n", g.origID[v], inCC[v]);
      for (int v = 0; v < g.nodes; ++v) for (int j = g.nindex[v]; j < g.nindex[v + 1]; ++j) {
        const int n = edge[j].node >> 1;
        if (v < n) fprintf(raw, "edge,%d,%d,%d,%d\n", g.origID[v], g.origID[n], edge[j].tree, edge[j].negative);
      }
      const bool rawOK = !ferror(raw);
      const int rawClose = fclose(raw);
      require(rawOK && rawClose == 0, "could not write raw counts file");
    }
    freeGraph(g);
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "ERROR: %s\n", e.what()); return 1;
  }
}
