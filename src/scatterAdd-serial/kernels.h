#define MAX_THREADS_PER_BLOCK 512

void scatterAdd_kernel(int *idx, float *src, float *out,
                       int batch_size, int output_size, int vector_dim)
{
  for (int d = 0; d < vector_dim; d++) {
    for (int i = 0; i < batch_size; i++) {
      out[idx[i] * vector_dim + d] += src[i * vector_dim + d];
    }
  }
}

void scatterAdd2_kernel(int *idx, float *src, float *out,
                        int batch_size, int output_size, int vector_dim)
{
  for (int i = 0; i < batch_size; i++) {
    for (int d = 0; d < vector_dim; d++) {
      out[idx[i] * vector_dim + d] += src[i * vector_dim + d];
    }
  }
}
