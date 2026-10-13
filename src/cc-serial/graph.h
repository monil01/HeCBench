#pragma once
#include <vector>

struct Graph {
    int nodes = 0;
    int edges = 0;
    std::vector<int> index, neighbors, weights;
};

Graph read_graph(const char *filename);
