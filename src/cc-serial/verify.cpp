#include "cc.h"
#include <cstdio>
#include <vector>

// Independent iterative graph traversal, no parent links or encoder reuse.
// Ascending traversal starts establish the expected minimum vertex IDs.
bool verify_cc(const Graph &graph, const int *status)
{
    std::vector<unsigned char> seen(graph.nodes, 0);
    std::vector<int> stack;
    for (int start = 0; start < graph.nodes; ++start) {
        if (seen[start]) continue;
        seen[start] = 1;
        stack.push_back(start);
        while (!stack.empty()) {
            const int v = stack.back();
            stack.pop_back();
            if (status[v] != start) {
                std::fprintf(stderr, "ERROR: found incorrect ID value at node %d: %d != %d\n\n",
                             v, status[v], start);
                return false;
            }
            for (int i = graph.index[v]; i < graph.index[v + 1]; ++i) {
                const int neighbor = graph.neighbors[i];
                if (status[neighbor] != status[v]) {
                    std::fprintf(stderr, "ERROR: found adjacent nodes in different components\n\n");
                    return false;
                }
                if (!seen[neighbor]) {
                    seen[neighbor] = 1;
                    stack.push_back(neighbor);
                }
            }
        }
    }
    return true;
}
