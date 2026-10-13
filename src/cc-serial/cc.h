#pragma once
#include "graph.h"

void compute_cc(const Graph &graph, int *status, int *worklist);
bool verify_cc(const Graph &graph, const int *status);
