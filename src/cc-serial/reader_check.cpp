#include "graph.h"
#include <cstdio>
#include <exception>
#include <vector>

static bool write_case(const char *path, const std::vector<int> &data)
{
    FILE *file = std::fopen(path, "wb");
    if (!file) return false;
    const bool ok = data.empty() ||
        std::fwrite(data.data(), sizeof(int), data.size(), file) == data.size();
    return std::fclose(file) == 0 && ok;
}

int main(int argc, char **argv)
{
    if (argc != 2) return 1;
    const std::vector<std::vector<int>> good = {
        {2, 2, 0, 1, 2, 1, 0},
        {2, 2, 0, 1, 2, 1, 0, 99, -7},
        {3, 0, 0, 0, 0, 0}
    };
    for (std::size_t i = 0; i < good.size(); ++i) {
        if (!write_case(argv[1], good[i])) return 2;
        const Graph graph = read_graph(argv[1]);
        if (i < 2) {
            if (graph.nodes != 2 || graph.edges != 2 || graph.index != std::vector<int>({0, 1, 2}) ||
                graph.neighbors != std::vector<int>({1, 0})) return 3;
            if (i == 0 && !graph.weights.empty()) return 4;
            if (i == 1 && graph.weights != std::vector<int>({99, -7})) return 5;
        } else if (graph.nodes != 3 || graph.edges != 0 || !graph.neighbors.empty() ||
                   graph.index != std::vector<int>({0, 0, 0, 0}) || !graph.weights.empty()) return 6;
    }
    const std::vector<std::vector<int>> bad = {
        {}, {1}, {0, 0}, {1, -1},
        {2, 2, 0, 1},
        {2, 2, 1, 1, 2, 1, 0},
        {2, 2, 0, 1, 1, 1, 0},
        {2, 2, 0, 3, 2, 1, 0},
        {2, 2, 0, -1, 2, 1, 0},
        {2, 2, 0, 1, 2, 1},
        {2, 2, 0, 1, 2, -1, 0},
        {2, 2, 0, 1, 2, 2, 0},
        {2, 2, 0, 1, 2, 1, 0, 99}
    };
    for (const auto &data : bad) {
        if (!write_case(argv[1], data)) return 7;
        bool rejected = false;
        try { read_graph(argv[1]); }
        catch (const std::exception &) { rejected = true; }
        if (!rejected) return 8;
    }
    std::printf("PASS: 3 exact binary-reader cases and 13 malformed-file rejections\n");
    return 0;
}
