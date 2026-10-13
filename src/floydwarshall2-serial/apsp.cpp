// ECL-APSP serial translation. See LICENSE for source attribution and terms.
#include "apsp.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>

static double seconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

static void read_ints(std::ifstream& file, int* out, size_t count,
                      const char* what) {
  if (count && !file.read(reinterpret_cast<char*>(out), count * sizeof(int)))
    throw std::runtime_error(std::string("failed to read ") + what);
}

Graph read_graph(const char* filename) {
  std::ifstream file(filename, std::ios::binary);
  if (!file) throw std::runtime_error(std::string("could not open file ") + filename);
  Graph g;
  read_ints(file, &g.nodes, 1, "valid nodes");
  read_ints(file, &g.edges, 1, "valid edges");
  if (g.nodes < 1 || g.nodes > INT_MAX - 63 || g.edges < 0)
    throw std::runtime_error("invalid graph dimensions");
  g.offsets.resize(static_cast<size_t>(g.nodes) + 1);
  g.neighbors.resize(g.edges);
  g.weights.resize(g.edges);
  read_ints(file, g.offsets.data(), g.offsets.size(), "neighbor index list");
  if (g.offsets.front() != 0 || g.offsets.back() != g.edges)
    throw std::runtime_error("invalid neighbor index endpoints");
  for (int i = 0; i < g.nodes; ++i)
    if (g.offsets[i] < 0 || g.offsets[i] > g.offsets[i+1])
      throw std::runtime_error("neighbor index list must be non-decreasing");
  read_ints(file, g.neighbors.data(), g.neighbors.size(), "neighbor list");
  for (int neighbor : g.neighbors)
    if (neighbor < 0 || neighbor >= g.nodes)
      throw std::runtime_error("invalid node index in neighbor list");
  if (g.edges && file.peek() == std::char_traits<char>::eof())
    throw std::runtime_error("input graph has no edge weights");
  read_ints(file, g.weights.data(), g.weights.size(), "edge weights");
  for (int& weight : g.weights) {
    // The source's abs(INT_MIN) and sums outside int range are undefined.
    if (weight < -infinity_distance || weight > infinity_distance)
      throw std::runtime_error("edge weight outside safe 32-bit distance range");
    if (weight < 0) weight = -weight;
  }
  return g;
}

void initialize_matrix(const Graph& g, int stride, std::vector<int>& matrix) {
  std::fill(matrix.begin(), matrix.end(), infinity_distance);
  for (int i = 0; i < g.nodes; ++i) {
    matrix[static_cast<size_t>(i) * stride + i] = 0;
    for (int e = g.offsets[i]; e < g.offsets[i+1]; ++e)
      matrix[static_cast<size_t>(i) * stride + g.neighbors[e]] = g.weights[e];
  }
}

void floyd_warshall(int stride, std::vector<int>& matrix) {
  // Serial k/i/j recurrence over the full 64-padded matrix. Padding has
  // infinity even on its diagonal, exactly as CUDA init1 does.
  for (int k = 0; k < stride; ++k) {
    const int* row_k = matrix.data() + static_cast<size_t>(k) * stride;
    for (int i = 0; i < stride; ++i) {
      int* row_i = matrix.data() + static_cast<size_t>(i) * stride;
      const int ik = row_i[k];
      // Nonnegative distances are capped at the infinity sentinel.
      // An unreachable i->k cannot improve any i->j distance.
      if (ik == infinity_distance) continue;
      for (int j = 0; j < stride; ++j) {
        const int candidate = ik + row_k[j];
        row_i[j] = std::min(row_i[j], candidate);
      }
    }
  }
}

std::vector<int> dijkstra_reference(const Graph& g, double& init_seconds,
                                   double& compute_seconds) {
  auto start = std::chrono::steady_clock::now();
  const size_t count = static_cast<size_t>(g.nodes) * g.nodes;
  std::vector<int> adjacency(count, infinity_distance), result(count);
  // Independent initialization, preserving source overwrite order for
  // duplicate edges and explicit self-loops.
  for (int i = 0; i < g.nodes; ++i)
    for (int j = 0; j < g.nodes; ++j)
      if (i == j) adjacency[static_cast<size_t>(i) * g.nodes + j] = 0;
  for (int source = 0; source < g.nodes; ++source)
    for (int e = g.offsets[source]; e != g.offsets[source+1]; ++e)
      adjacency[static_cast<size_t>(source) * g.nodes + g.neighbors[e]] = g.weights[e];
  std::vector<int> distance(g.nodes);
  std::vector<unsigned char> visited(g.nodes);
  init_seconds = seconds(start);
  start = std::chrono::steady_clock::now();
  for (int source = 0; source < g.nodes; ++source) {
    // Seed with one-step distances, including the original diagonal. This
    // retains positive explicit self-loops instead of assuming distance 0.
    for (int v = 0; v < g.nodes; ++v)
      distance[v] = adjacency[static_cast<size_t>(source) * g.nodes + v];
    std::fill(visited.begin(), visited.end(), 0);
    for (int step = 0; step < g.nodes; ++step) {
      int vertex = -1;
      for (int v = 0; v < g.nodes; ++v)
        if (!visited[v] && (vertex < 0 || distance[v] < distance[vertex])) vertex = v;
      if (vertex < 0 || distance[vertex] == infinity_distance) break;
      visited[vertex] = 1;
      for (int v = 0; v < g.nodes; ++v) {
        if (visited[v]) continue;
        const int candidate = distance[vertex] + adjacency[static_cast<size_t>(vertex) * g.nodes + v];
        if (candidate < distance[v]) distance[v] = candidate;
      }
    }
    for (int v = 0; v < g.nodes; ++v)
      result[static_cast<size_t>(source) * g.nodes + v] = distance[v];
  }
  compute_seconds = seconds(start);
  return result;
}
