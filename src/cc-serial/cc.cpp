// Sequential ECL-CC initialization, degree worklists, hooking and flattening.
// Derived from Texas State University's ECL-CC; see LICENSE.
#include "cc.h"
#include <algorithm>

static int representative(int vertex, int *status)
{
    int current = status[vertex];
    if (current != vertex) {
        int previous = vertex;
        int next;
        while (current > (next = status[current])) {
            status[previous] = next;
            previous = current;
            current = next;
        }
    }
    return current;
}

static void process_vertex(const Graph &graph, int vertex, int *status)
{
    for (int i = graph.index[vertex]; i < graph.index[vertex + 1]; ++i) {
        const int neighbor = graph.neighbors[i];
        if (vertex > neighbor) {
            // With no competing threads both representatives are current roots:
            // atomic CAS retries collapse to a single ordinary parent update.
            const int a = representative(vertex, status);
            const int b = representative(neighbor, status);
            if (a != b) status[std::max(a, b)] = std::min(a, b);
        }
    }
}

void compute_cc(const Graph &graph, int *status, int *worklist)
{
    // init: exactly the source's first smaller neighbor, not the smallest neighbor.
    for (int v = 0; v < graph.nodes; ++v) {
        int m = v;
        for (int i = graph.index[v]; m == v && i < graph.index[v + 1]; ++i)
            m = std::min(m, graph.neighbors[i]);
        status[v] = m;
    }
    int top_low = 0, top_high = graph.nodes - 1;
    // compute1: direct low-degree work and enqueue all other eligible vertices.
    for (int v = 0; v < graph.nodes; ++v) {
        if (v != status[v]) {
            const int degree = graph.index[v + 1] - graph.index[v];
            if (degree <= 16) process_vertex(graph, v, status);
            else if (degree <= 352) worklist[top_low++] = v;
            else worklist[top_high--] = v;
        }
    }
    // compute2 and compute3: all medium and high degree edges, sequentially.
    for (int i = 0; i < top_low; ++i) process_vertex(graph, worklist[i], status);
    for (int i = graph.nodes - 1; i > top_high; --i) process_vertex(graph, worklist[i], status);
    // flatten: final minimum-vertex component IDs, just as in the source.
    for (int v = 0; v < graph.nodes; ++v) {
        int root = status[v];
        while (root > status[root]) root = status[root];
        status[v] = root;
    }
}
