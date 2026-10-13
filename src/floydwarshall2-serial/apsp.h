#pragma once
#include <climits>
#include <vector>

static_assert(sizeof(int) == 4, "ECL graph format requires 32-bit int");
constexpr int infinity_distance = INT_MAX / 2;
struct Graph {
  int nodes = 0;
  int edges = 0;
  std::vector<int> offsets, neighbors, weights;
};
Graph read_graph(const char* filename);
void initialize_matrix(const Graph& graph, int stride, std::vector<int>& matrix);
void floyd_warshall(int stride, std::vector<int>& matrix);
// Independent all-source Dijkstra oracle, including last-edge-wins semantics.
std::vector<int> dijkstra_reference(const Graph& graph, double& init_seconds,
                                   double& compute_seconds);
