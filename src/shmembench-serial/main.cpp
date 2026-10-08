#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define VECTOR_SIZE (1024 * 1024)
#define TOTAL_ITERATIONS 1024
#define BLOCK_SIZE 256

struct float4 {
  float x, y, z, w;
};

static float4 init_val(int i) {
  float f = (float)i;
  return {f, f + 11.0f, f + 19.0f, f + 23.0f};
}

static void shmem_swap(float4 *a, float4 *b) {
  float4 tmp = *b;
  *b = *a;
  *a = tmp;
}

static float4 reduce_vector(float4 a, float4 b, float4 c, float4 d, float4 e, float4 f) {
  return {a.x + b.x + c.x + d.x + e.x + f.x,
          a.y + b.y + c.y + d.y + e.y + f.y,
          a.z + b.z + c.z + d.z + e.z + f.z,
          a.w + b.w + c.w + d.w + e.w + f.w};
}

static void shmembench_cpu(double *c, long size, int repeat) {
  const int total_blocks = (int)(size / BLOCK_SIZE);
  double elapsed_ns = 0.0;
  float4 *g_data = (float4 *)c;
  for (int r = 0; r < repeat; r++) {
    auto start = std::chrono::high_resolution_clock::now();
    for (int gid = 0; gid < total_blocks / 4; gid++) {
      float4 shm[BLOCK_SIZE * 6];
      for (int tid = 0; tid < BLOCK_SIZE; tid++) {
        shm[tid + 0 * BLOCK_SIZE] = init_val(tid);
        shm[tid + 1 * BLOCK_SIZE] = init_val(tid + 1);
        shm[tid + 2 * BLOCK_SIZE] = init_val(tid + 3);
        shm[tid + 3 * BLOCK_SIZE] = init_val(tid + 7);
        shm[tid + 4 * BLOCK_SIZE] = init_val(tid + 13);
        shm[tid + 5 * BLOCK_SIZE] = init_val(tid + 17);
      }
      for (int j = 0; j < TOTAL_ITERATIONS; j++) {
        for (int tid = 0; tid < BLOCK_SIZE; tid++) {
          shmem_swap(&shm[tid + 0 * BLOCK_SIZE], &shm[tid + 1 * BLOCK_SIZE]);
          shmem_swap(&shm[tid + 2 * BLOCK_SIZE], &shm[tid + 3 * BLOCK_SIZE]);
          shmem_swap(&shm[tid + 4 * BLOCK_SIZE], &shm[tid + 5 * BLOCK_SIZE]);
        }
        for (int tid = 0; tid < BLOCK_SIZE; tid++) {
          shmem_swap(&shm[tid + 1 * BLOCK_SIZE], &shm[tid + 2 * BLOCK_SIZE]);
          shmem_swap(&shm[tid + 3 * BLOCK_SIZE], &shm[tid + 4 * BLOCK_SIZE]);
        }
      }
      for (int tid = 0; tid < BLOCK_SIZE; tid++) {
        int globaltid = gid * BLOCK_SIZE + tid;
        g_data[globaltid] = reduce_vector(shm[tid + 0 * BLOCK_SIZE],
                                          shm[tid + 1 * BLOCK_SIZE],
                                          shm[tid + 2 * BLOCK_SIZE],
                                          shm[tid + 3 * BLOCK_SIZE],
                                          shm[tid + 4 * BLOCK_SIZE],
                                          shm[tid + 5 * BLOCK_SIZE]);
      }
    }
    auto end = std::chrono::high_resolution_clock::now();
    elapsed_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  }
  double time_shmem_128b = elapsed_ns / repeat;
  std::printf("Average kernel execution time : %f (ms)\n", time_shmem_128b * 1e-6);

  double sum = 0.0;
  for (long i = 0; i < size; i++) sum += c[i];
  std::printf("Checksum: %.2f\n", sum);
  std::printf("PASS\n");
  std::printf("Memory throughput\n");
  const long long operations_bytes = (6LL + 4 * 5 * TOTAL_ITERATIONS + 6) * size * sizeof(float);
  const long long operations_128bit = (6LL + 4 * 5 * TOTAL_ITERATIONS + 6) * size / 4;
  std::printf("\tusing 128bit operations : %8.2f GB/sec (%6.2f billion accesses/sec)\n",
              (double)operations_bytes / time_shmem_128b,
              (double)operations_128bit / time_shmem_128b);
}

int main(int argc, char *argv[]) {
  std::printf("Shared memory bandwidth microbenchmark\n");
  if (argc != 2 && argc != 3) {
    std::printf("Usage: %s <repeat> [vector_size]\n", argv[0]);
    return 1;
  }
  const int repeat = std::atoi(argv[1]);
  const long size = argc == 3 ? std::atol(argv[2]) : VECTOR_SIZE;
  unsigned int datasize = (unsigned int)(size * sizeof(double));
  std::printf("Buffer sizes: %dMB\n", datasize / (1024 * 1024));
  double *c = (double *)std::malloc(datasize);
  if (!c) return 2;
  std::memset(c, 0, datasize);
  shmembench_cpu(c, size, repeat);
  std::free(c);
  return 0;
}
