// ECL-APSP serial translation. See LICENSE for source attribution and terms.
#include "apsp.h"
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <stdexcept>

int main(int argc, char* argv[]) {
  std::printf("ECL-APSP v1.0 (%s)\n", __FILE__);
  std::printf("Copyright 2021 Texas State University\n");
  if (argc != 3) {
    std::fprintf(stderr, "USAGE: %s <input_graph_name> <repeat>\n\n", argv[0]);
    return 1;
  }
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(argv[2], &end, 10);
  if (errno || end == argv[2] || *end || parsed <= 0 || parsed > INT_MAX) {
    std::fprintf(stderr, "ERROR: repeat must be a positive 32-bit integer\n");
    return 1;
  }
  const int repeat = static_cast<int>(parsed);
  try {
    const Graph graph = read_graph(argv[1]);
    std::printf("input: %s\nnodes: %d\nedges: %d\n", argv[1], graph.nodes, graph.edges);
    const int upper = ((graph.nodes + 63) / 64) * 64;
    if (static_cast<size_t>(upper) > std::numeric_limits<size_t>::max() / sizeof(int) / upper)
      throw std::runtime_error("matrix size overflow");
    std::vector<int> matrix(static_cast<size_t>(upper) * upper);
    std::printf("CPU matrix size: %.1f MB\n", matrix.size() * sizeof(int) / (1024.0 * 1024.0));
    auto start = std::chrono::steady_clock::now();
    for (int r = 0; r < repeat; ++r) initialize_matrix(graph, upper, matrix);
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("Average kernel (initialization) time: %10.6f s\n", elapsed / repeat);
    start = std::chrono::steady_clock::now();
    // Source repeats computation on the already closed matrix, without
    // resetting it between compute iterations. Execute every requested pass.
    for (int r = 0; r < repeat; ++r) floyd_warshall(upper, matrix);
    elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("Average kernel (compute) time: %10.6f s\n", elapsed / repeat);
    double init_seconds = 0, compute_seconds = 0;
    const auto expected = dijkstra_reference(graph, init_seconds, compute_seconds);
    std::printf("CPU init time: %10.6f s\nCPU comp time: %10.6f s\n", init_seconds, compute_seconds);
    size_t differences = 0;
    for (int i = 0; i < graph.nodes; ++i)
      for (int j = 0; j < graph.nodes; ++j)
        if (matrix[static_cast<size_t>(i) * upper + j] != expected[static_cast<size_t>(i) * graph.nodes + j])
          ++differences;
    if (differences) {
      std::printf("ERROR: results differ in %zu places!\n", differences);
      return 1;
    }
    std::printf("results match\n");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "ERROR: %s\n", error.what());
    return 1;
  }
  return 0;
}
