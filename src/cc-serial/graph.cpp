// ECL binary CSR format from Texas State University; see LICENSE.
#include "graph.h"
#include <fstream>
#include <stdexcept>
#include <string>

static void read_array(std::ifstream &file, std::vector<int> &data, const char *error)
{
    const auto bytes = static_cast<std::streamsize>(data.size() * sizeof(int));
    if (bytes && !file.read(reinterpret_cast<char *>(data.data()), bytes))
        throw std::runtime_error(error);
}

Graph read_graph(const char *filename)
{
    static_assert(sizeof(int) == 4, "ECL files require 32-bit native integers");
    std::ifstream file(filename, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("could not open file ") + filename);
    Graph graph;
    if (!file.read(reinterpret_cast<char *>(&graph.nodes), sizeof(int)) || graph.nodes < 1)
        throw std::runtime_error("failed to read valid nodes");
    if (!file.read(reinterpret_cast<char *>(&graph.edges), sizeof(int)) || graph.edges < 0)
        throw std::runtime_error("failed to read valid edges");
    graph.index.resize(static_cast<std::size_t>(graph.nodes) + 1);
    graph.neighbors.resize(graph.edges);
    read_array(file, graph.index, "failed to read neighbor index list");
    if (graph.index.front() != 0)
        throw std::runtime_error("neighbor index list always starts at value 0");
    if (graph.index.back() != graph.edges)
        throw std::runtime_error("final value in the neighbor index list equals the total number of edges");
    for (int v = 0; v < graph.nodes; ++v)
        if (graph.index[v] > graph.index[v + 1])
            throw std::runtime_error("neighbor index list must contain non-decreasing values");
    read_array(file, graph.neighbors, "failed to read neighbor list");
    for (int neighbor : graph.neighbors)
        if (neighbor < 0 || neighbor >= graph.nodes)
            throw std::runtime_error("value in neighbor list must be a valid node index");
    // Like the source helper, weights are optional and ignored by CC.
    if (graph.edges) {
        graph.weights.resize(graph.edges);
        const auto bytes = static_cast<std::streamsize>(graph.weights.size() * sizeof(int));
        file.read(reinterpret_cast<char *>(graph.weights.data()), bytes);
        if (file.gcount() == 0) graph.weights.clear();
        else if (file.gcount() != bytes) throw std::runtime_error("failed to read edge weights");
    }
    return graph;
}
