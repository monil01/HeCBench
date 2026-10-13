// ECL-CC serial host reference. Copyright/provenance retained in LICENSE.
#include "cc.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <set>
#include <vector>

int main(int argc, char **argv)
{
    std::printf("ECL-CC v1.1 (%s)\n", __FILE__);
    std::printf("Copyright 2017-2020 Texas State University\n");
    if (argc != 3) {
        std::fprintf(stderr, "USAGE: %s <input_file_name> <repeat>\n\n", argv[0]);
        return 255;
    }
    try {
        const Graph graph = read_graph(argv[1]);
        const int repeat = std::atoi(argv[2]);
        if (repeat <= 0) {
            std::fprintf(stderr, "ERROR: repeat must be positive\n\n");
            return 255;
        }
        std::vector<int> status(graph.nodes), worklist(graph.nodes);
        std::printf("input graph: %d nodes and %d edges (%s)\n", graph.nodes, graph.edges, argv[1]);
        std::printf("average degree: %.2f edges per node\n", 1.0 * graph.edges / graph.nodes);
        int min_degree = graph.nodes, max_degree = 0;
        for (int v = 0; v < graph.nodes; ++v) {
            const int degree = graph.index[v + 1] - graph.index[v];
            min_degree = std::min(min_degree, degree);
            max_degree = std::max(max_degree, degree);
        }
        std::printf("minimum degree: %d edges\n", min_degree);
        std::printf("maximum degree: %d edges\n", max_degree);
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < repeat; ++i)
            compute_cc(graph, status.data(), worklist.data());
        const auto end = std::chrono::steady_clock::now();
        const float runtime = std::chrono::duration<double>(end - start).count() / repeat;
        std::printf("Average serial execution time: %.4f s\n", runtime);
        std::printf("throughput: %.3f Mnodes/s\n", graph.nodes * 0.000001 / runtime);
        std::printf("throughput: %.3f Medges/s\n", graph.edges * 0.000001 / runtime);
        const std::set<int> components(status.begin(), status.end());
        std::printf("number of connected components: %zu\n", components.size());
        const bool ok = verify_cc(graph, status.data());
        std::printf("%s\n", ok ? "PASS" : "FAIL");
        return ok ? 0 : 1;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "ERROR: %s\n\n", error.what());
        return 255;
    }
}
