#include "cc.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static Graph csr(const std::vector<std::vector<int>> &adjacency)
{
    Graph graph;
    graph.nodes = static_cast<int>(adjacency.size());
    graph.index.push_back(0);
    for (const auto &neighbors : adjacency) {
        graph.neighbors.insert(graph.neighbors.end(), neighbors.begin(), neighbors.end());
        graph.index.push_back(static_cast<int>(graph.neighbors.size()));
    }
    graph.edges = static_cast<int>(graph.neighbors.size());
    return graph;
}

static void edge(std::vector<std::vector<int>> &adjacency, int a, int b)
{
    adjacency[a].push_back(b);
    adjacency[b].push_back(a);
}

static Graph fixture()
{
    std::vector<std::vector<int>> adjacency(451);
    for (int a = 0; a < 40; ++a)
        for (int b = 0; b < a; ++b) edge(adjacency, a, b);
    for (int v = 40; v < 440; ++v) edge(adjacency, v, 440);
    for (int v = 442; v < 450; ++v) edge(adjacency, v, v - 1);
    std::mt19937 rng(20261013);
    for (auto &neighbors : adjacency) std::shuffle(neighbors.begin(), neighbors.end(), rng);
    return csr(adjacency);
}

static bool check(const Graph &graph)
{
    std::vector<int> status(graph.nodes), worklist(graph.nodes);
    compute_cc(graph, status.data(), worklist.data());
    return verify_cc(graph, status.data());
}

int main(int argc, char **argv)
{
    if (argc == 3 && std::strcmp(argv[1], "--fixture") == 0) {
        const Graph graph = fixture();
        FILE *file = std::fopen(argv[2], "wb");
        if (!file) return 1;
        bool ok = std::fwrite(&graph.nodes, sizeof(int), 1, file) == 1;
        ok = (std::fwrite(&graph.edges, sizeof(int), 1, file) == 1) && ok;
        ok = (std::fwrite(graph.index.data(), sizeof(int), graph.index.size(), file) == graph.index.size()) && ok;
        ok = (std::fwrite(graph.neighbors.data(), sizeof(int), graph.neighbors.size(), file) == graph.neighbors.size()) && ok;
        ok = (std::fclose(file) == 0) && ok;
        std::printf("SMOKE ONLY fixture: %d nodes, %d directed CSR entries, 4 components\n", graph.nodes, graph.edges);
        return ok ? 0 : 1;
    }
    int cases = 0;
    // Exhaust all simple undirected graphs up to six vertices.
    for (int nodes = 1; nodes <= 6; ++nodes) {
        const int possible = nodes * (nodes - 1) / 2;
        for (unsigned mask = 0; mask < (1u << possible); ++mask) {
            std::vector<std::vector<int>> adjacency(nodes);
            int bit = 0;
            for (int a = 0; a < nodes; ++a)
                for (int b = 0; b < a; ++b, ++bit)
                    if (mask & (1u << bit)) edge(adjacency, a, b);
            if (!check(csr(adjacency))) return 1;
            ++cases;
        }
    }
    std::mt19937 rng(20261013);
    for (int n = 0; n < 200; ++n) {
        const int nodes = 1 + static_cast<int>(rng() % 500);
        std::vector<std::vector<int>> adjacency(nodes);
        for (int i = 0; i < nodes * 10; ++i)
            edge(adjacency, rng() % nodes, rng() % nodes);
        for (auto &neighbors : adjacency) std::shuffle(neighbors.begin(), neighbors.end(), rng);
        if (!check(csr(adjacency))) return 2;
        ++cases;
    }
    // Source worklist threshold boundaries, including high-degree vertex bridges.
    for (int degree : {16, 17, 352, 353, 1000}) {
        std::vector<std::vector<int>> adjacency(degree + 3);
        for (int v = 0; v < degree; ++v) edge(adjacency, v, degree);
        edge(adjacency, degree + 1, degree - 1);
        if (!check(csr(adjacency))) return 3;
        ++cases;
    }
    const Graph smoke = fixture();
    if (!check(smoke)) return 4;
    ++cases;
    std::vector<int> labels(smoke.nodes), worklist(smoke.nodes);
    compute_cc(smoke, labels.data(), worklist.data());
    // Analytic expected labels provide an additional fixture check.
    for (int v = 0; v < smoke.nodes; ++v) {
        const int expected = v < 40 ? 0 : v < 441 ? 40 : v < 450 ? 441 : 450;
        if (labels[v] != expected) return 5;
    }
    ++labels[0];
    if (verify_cc(smoke, labels.data())) return 6;
    --labels[0];
    for (int &label : labels) label = 0;
    if (verify_cc(smoke, labels.data())) return 7;
    compute_cc(smoke, labels.data(), worklist.data());
    labels[1] = 1;
    if (verify_cc(smoke, labels.data())) return 8;
    compute_cc(smoke, labels.data(), worklist.data());
    labels[0] = -1;
    if (verify_cc(smoke, labels.data())) return 9;
    std::printf("PASS: %d independent traversal cases; degree thresholds, analytic fixture labels and mutation rejection checked\n", cases);
    return 0;
}
