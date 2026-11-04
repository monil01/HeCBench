#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <queue>
#include <string>
#include <vector>

struct Edge { int dst; int weight; };
struct Item {
  int distance, node;
  bool operator>(const Item &other) const { return distance > other.distance; }
};

static bool read_graph(const std::string &path, int &source,
                       std::vector<int> &starts, std::vector<int> &counts,
                       std::vector<Edge> &edges) {
  std::ifstream in(path);
  int nodes = 0, edge_count = 0;
  if (!(in >> nodes >> edge_count >> source) || nodes <= 0 || edge_count < 0 ||
      source < 0 || source >= nodes) return false;
  starts.resize(nodes);
  counts.resize(nodes);
  for (int i = 0; i < nodes; ++i) {
    int start = 0, count = 0;
    if (!(in >> start >> count) || start < 0 || start > edge_count ||
        count < 0 || count > edge_count - start) return false;
    starts[i] = start;
    counts[i] = count;
  }
  edges.resize(edge_count);
  for (int i = 0; i < edge_count; ++i) {
    if (!(in >> edges[i].dst >> edges[i].weight) || edges[i].dst < 0 ||
        edges[i].dst >= nodes || edges[i].weight < 0) return false;
  }
  return true;
}

static bool verify(const std::vector<int> &distance, const std::string &path) {
  std::ifstream in(path);
  int count = 0;
  if (!(in >> count) || count != static_cast<int>(distance.size())) return false;
  for (int i = 0; i < count; ++i) {
    int node = -1, expected = 0;
    if (!(in >> node >> expected) || node != i || expected != distance[i]) return false;
  }
  return true;
}

int main(int argc, char **argv) {
  std::string input = "input/sssp_input.dat";
  std::string comparison = "input/sssp_output.dat";
  int warmup = 0, reps = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "-h")) {
      std::cout << "Usage: ./main [-f input] [-c expected] [-w warmup] [-r reps]\n";
      return 0;
    }
    if (i + 1 >= argc) return 2;
    if (!std::strcmp(argv[i], "-f")) input = argv[++i];
    else if (!std::strcmp(argv[i], "-c")) comparison = argv[++i];
    else if (!std::strcmp(argv[i], "-w")) warmup = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "-r")) reps = std::atoi(argv[++i]);
    else return 2;
  }
  int source = 0;
  std::vector<int> starts;
  std::vector<int> counts;
  std::vector<Edge> edges;
  if (!read_graph(input, source, starts, counts, edges)) {
    std::cerr << "Error: failed to read graph " << input << "\n";
    return 1;
  }
  std::vector<int> distance(starts.size(), INT_MAX);
  for (int iteration = 0; iteration < warmup + reps; ++iteration) {
    std::fill(distance.begin(), distance.end(), INT_MAX);
    distance[source] = 0;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> pending;
    pending.push({0, source});
    while (!pending.empty()) {
      Item current = pending.top(); pending.pop();
      if (current.distance != distance[current.node]) continue;
      for (int i = starts[current.node];
           i < starts[current.node] + counts[current.node]; ++i) {
        const Edge &edge = edges[i];
        if (current.distance <= INT_MAX - edge.weight &&
            current.distance + edge.weight < distance[edge.dst]) {
          distance[edge.dst] = current.distance + edge.weight;
          pending.push({distance[edge.dst], edge.dst});
        }
      }
    }
  }
  if (!verify(distance, comparison)) {
    std::cout << "FAIL\n";
    return 1;
  }
  std::cout << "PASS\n";
  return 0;
}
