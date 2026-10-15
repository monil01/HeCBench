#include "bfs.h"
#include "capture.h"
#include <chrono>
#include <cstdio>
// Original OMP ascending vertex/edge order, complete phase boundary.
void bfs_expand(int no_of_nodes,const Node*d_graph_nodes,const int*d_graph_edges,char*d_graph_mask,char*d_updating_graph_mask,const char*d_graph_visited,int*d_cost){
for (int tid = 0; tid < no_of_nodes; tid++) {
        if(d_graph_mask[tid]){
          d_graph_mask[tid]=0;
          const int num_edges = d_graph_nodes[tid].no_of_edges;
          const int starting = d_graph_nodes[tid].starting;

          for(int i=starting; i<(num_edges + starting); i++) {
            int id = d_graph_edges[i];
            if(!d_graph_visited[id]){
              d_cost[id]=d_cost[tid]+1;
              d_updating_graph_mask[id]=1;
            }
          }
        }  
      }
}
char bfs_promote(int no_of_nodes,char*d_graph_mask,char*d_updating_graph_mask,char*d_graph_visited){
  char d_over[1]={0};
for (int tid = 0; tid < no_of_nodes; tid++) {
        if(d_updating_graph_mask[tid]){
          d_graph_mask[tid]=1;
          d_graph_visited[tid]=1;
          d_over[0]=1;
          d_updating_graph_mask[tid]=0;
        }
      }
  return d_over[0];
}
void run_bfs_gpu(int no_of_nodes, Node *d_graph_nodes, int edge_list_size, \
    int *d_graph_edges, char *d_graph_mask, char *d_updating_graph_mask, \
    char *d_graph_visited, int *d_cost)
{
  char d_over[1];

  {
    long time = 0;int level=0;
    bfs_snapshot(-1,1,no_of_nodes,d_graph_mask,d_updating_graph_mask,d_graph_visited,d_cost,"serial");
    do {
      d_over[0] = 0;

      auto start = std::chrono::steady_clock::now();

      bfs_expand(no_of_nodes,d_graph_nodes,d_graph_edges,d_graph_mask,d_updating_graph_mask,d_graph_visited,d_cost);
      d_over[0]=bfs_promote(no_of_nodes,d_graph_mask,d_updating_graph_mask,d_graph_visited);

      auto end = std::chrono::steady_clock::now();
      time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      bfs_snapshot(level++,d_over[0],no_of_nodes,d_graph_mask,d_updating_graph_mask,d_graph_visited,d_cost,"serial");


    } while (d_over[0]);

    printf("Total kernel execution time : %f (us)\n", time * 1e-3f);
  }
}
