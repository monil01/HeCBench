#include "bfs.h"
#include <fstream>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
static int integer(std::ifstream&in){long long n;if(!(in>>n)||n<INT_MIN||n>INT_MAX)throw std::runtime_error("Invalid/missing int32 graph token");return int(n);}
Graph read_graph(const char*path){
  std::ifstream in(path);if(!in)throw std::runtime_error("Error Reading graph file");
  in.seekg(0,std::ios::end);auto bytes=in.tellg();in.seekg(0);
  int n=integer(in);if(n<=0||bytes<0||uint64_t(n)>uint64_t(bytes)/4)throw std::runtime_error("Invalid node count/truncated node table");
  Graph g;g.nodes.resize(n);
  for(int i=0;i<n;++i){g.nodes[i].starting=integer(in);g.nodes[i].no_of_edges=integer(in);}
  g.file_source=integer(in);int e=integer(in);
  if(e<=0||uint64_t(e)>uint64_t(bytes)/4)throw std::runtime_error("Invalid edge count/truncated edge table");
  g.edges.resize(e);for(int i=0;i<e;++i){g.edges[i]=integer(in);(void)integer(in);}
  // Original parsed file-source and edge weights intentionally ignored.
  if(!check_graph(n,g.nodes.data(),e,g.edges.data(),0))throw std::runtime_error("Graph check failed. Aborting.");
  return g;
}
bool check_graph(int no_of_nodes, const Node *h_graph_nodes, int edge_list_size,
    const int *h_graph_edges, int source)
{
  if (no_of_nodes <= 0) {
    fprintf(stderr, "Invalid graph: no_of_nodes (%d) must be positive\n", no_of_nodes);
    return false;
  }
  if (edge_list_size <= 0) {
    fprintf(stderr, "Invalid graph: edge_list_size (%d) must be positive\n", edge_list_size);
    return false;
  }
  if (source < 0 || source >= no_of_nodes) {
    fprintf(stderr, "Invalid graph: source (%d) out of range [0, %d)\n", source, no_of_nodes);
    return false;
  }

  // Each node's edge range must lie within the edge list.
  long total_edges = 0;
  for (int i = 0; i < no_of_nodes; i++) {
    int starting = h_graph_nodes[i].starting;
    int num_edges = h_graph_nodes[i].no_of_edges;
    if (num_edges < 0) {
      fprintf(stderr, "Invalid graph: node %d has negative edge count (%d)\n", i, num_edges);
      return false;
    }
    if (starting < 0 || starting > edge_list_size) {
      fprintf(stderr, "Invalid graph: node %d starting offset (%d) out of range [0, %d]\n",
          i, starting, edge_list_size);
      return false;
    }
    if ((long)starting + num_edges > edge_list_size) {
      fprintf(stderr, "Invalid graph: node %d edge range [%d, %ld) exceeds edge_list_size (%d)\n",
          i, starting, (long)starting + num_edges, edge_list_size);
      return false;
    }
    total_edges += num_edges;
  }

  // Every edge must reference a valid node id.
  for (int i = 0; i < edge_list_size; i++) {
    int id = h_graph_edges[i];
    if (id < 0 || id >= no_of_nodes) {
      fprintf(stderr, "Invalid graph: edge %d references node id (%d) out of range [0, %d)\n",
          i, id, no_of_nodes);
      return false;
    }
  }

  printf("Graph check passed (#nodes = %d, #edges in list = %d, edges referenced = %ld)\n",
      no_of_nodes, edge_list_size, total_edges);
  return true;
}
