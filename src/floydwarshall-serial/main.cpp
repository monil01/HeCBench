#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define MAXDISTANCE 200

static void floyd_warshall(unsigned int* dist, unsigned int* path, unsigned int n)
{
  for (unsigned int k = 0; k < n; ++k) {
    for (unsigned int y = 0; y < n; ++y) {
      unsigned int row = y * n;
      for (unsigned int x = 0; x < n; ++x) {
        unsigned int old_weight = dist[row + x];
        unsigned int temp_weight = dist[row + k] + dist[k * n + x];
        if (temp_weight < old_weight) {
          dist[row + x] = temp_weight;
          path[row + x] = k;
        }
      }
    }
  }
}

int main(int argc, char** argv)
{
  if (argc != 4) {
    std::printf("Usage: %s <number of nodes> <iterations> <block size>\n", argv[0]);
    return 1;
  }

  unsigned int num_nodes = std::atoi(argv[1]);
  unsigned int num_iterations = std::atoi(argv[2]);
  unsigned int block_size = std::atoi(argv[3]);
  if (num_nodes == 0 || num_iterations == 0 || block_size == 0) {
    std::fprintf(stderr, "all arguments must be positive\n");
    return 1;
  }

  if (num_nodes % block_size != 0) {
    num_nodes = (num_nodes / block_size + 1) * block_size;
  }

  size_t matrix_size = static_cast<size_t>(num_nodes) * num_nodes;
  size_t matrix_bytes = matrix_size * sizeof(unsigned int);

  std::vector<unsigned int> path_matrix(matrix_size);
  std::vector<unsigned int> path_distance_matrix(matrix_size);
  std::vector<unsigned int> verification_path_matrix(matrix_size);
  std::vector<unsigned int> verification_distance_matrix(matrix_size);

  srand(2);
  for (unsigned int i = 0; i < num_nodes; ++i) {
    for (unsigned int j = 0; j < num_nodes; ++j) {
      path_distance_matrix[static_cast<size_t>(i) * num_nodes + j] = rand() % (MAXDISTANCE + 1);
    }
  }
  for (unsigned int i = 0; i < num_nodes; ++i) {
    path_distance_matrix[static_cast<size_t>(i) * num_nodes + i] = 0;
  }

  for (unsigned int i = 0; i < num_nodes; ++i) {
    for (unsigned int j = 0; j < i; ++j) {
      path_matrix[static_cast<size_t>(i) * num_nodes + j] = i;
      path_matrix[static_cast<size_t>(j) * num_nodes + i] = j;
    }
    path_matrix[static_cast<size_t>(i) * num_nodes + i] = i;
  }

  verification_distance_matrix = path_distance_matrix;
  verification_path_matrix = path_matrix;

  std::vector<unsigned int> work_distance(matrix_size);
  std::vector<unsigned int> work_path(matrix_size);

  double total_time_ns = 0.0;
  for (unsigned int iter = 0; iter < num_iterations; ++iter) {
    work_distance = path_distance_matrix;
    work_path = path_matrix;
    auto start = std::chrono::steady_clock::now();
    floyd_warshall(work_distance.data(), work_path.data(), num_nodes);
    auto end = std::chrono::steady_clock::now();
    total_time_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }

  std::printf("Average kernel execution time %f (s)\n", (total_time_ns * 1e-9) / num_iterations);

  floyd_warshall(verification_distance_matrix.data(), verification_path_matrix.data(), num_nodes);
  if (std::memcmp(work_distance.data(), verification_distance_matrix.data(), matrix_bytes) == 0) {
    std::printf("PASS\n");
  } else {
    std::printf("FAIL\n");
    if (num_nodes <= 8) {
      for (unsigned int i = 0; i < num_nodes; ++i) {
        for (unsigned int j = 0; j < num_nodes; ++j) {
          std::printf("host: %u ", verification_distance_matrix[static_cast<size_t>(i) * num_nodes + j]);
        }
        std::printf("\n");
      }
      for (unsigned int i = 0; i < num_nodes; ++i) {
        for (unsigned int j = 0; j < num_nodes; ++j) {
          std::printf("device: %u ", work_distance[static_cast<size_t>(i) * num_nodes + j]);
        }
        std::printf("\n");
      }
    }
    return 2;
  }

  return 0;
}
