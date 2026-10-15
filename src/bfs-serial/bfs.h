#pragma once
#include <vector>
struct Node {int starting;int no_of_edges;};
static_assert(sizeof(int)==4&&sizeof(Node)==8,"Original int32 BFS layout required");
struct Graph {std::vector<Node> nodes;std::vector<int> edges;int file_source=0;};
Graph read_graph(const char*);
bool check_graph(int,const Node*,int,const int*,int);
void bfs_expand(int,const Node*,const int*,char*,char*,const char*,int*);
char bfs_promote(int,char*,char*,char*);
void run_bfs_cpu(int,Node*,int,int*,char*,char*,char*,int*);
void run_bfs_gpu(int,Node*,int,int*,char*,char*,char*,int*);
