#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static int flat_3dim(int id1, int id2, int id3, int dim2, int dim3)
{
  return id1 * dim2 * dim3 + id2 * dim3 + id3;
}

static void concat_serial(const float *inp1, const float *inp2, float *output,
                          int sz0, int sz2, int sz1_1, int sz1_2)
{
  int nele = sz0 * sz2 * (sz1_1 + sz1_2);
  for (int idx = 0; idx < nele; idx++) {
    int idx_x = idx % sz2;
    int idx_y = idx / sz2;
    int idx1 = idx_y % (sz1_1 + sz1_2);
    int idx0 = idx_y / (sz1_1 + sz1_2);
    const float *src;
    int sz1;
    if (idx1 < sz1_1) {
      sz1 = sz1_1;
      src = inp1;
    } else {
      idx1 -= sz1_1;
      sz1 = sz1_2;
      src = inp2;
    }
    output[idx] = src[flat_3dim(idx0, idx1, idx_x, sz1, sz2)];
  }
}

static void concat_reference(const float *inp1, const float *inp2, float *output,
                             int sz0, int sz2, int sz1_1, int sz1_2)
{
  for (int idx0 = 0; idx0 < sz0; idx0++) {
    for (int idx1 = 0; idx1 < sz1_1 + sz1_2; idx1++) {
      for (int idx2 = 0; idx2 < sz2; idx2++) {
        int idx1_t = idx1;
        int sz1;
        const float *src;
        if (idx1_t < sz1_1) {
          sz1 = sz1_1;
          src = inp1;
        } else {
          idx1_t -= sz1_1;
          sz1 = sz1_2;
          src = inp2;
        }
        output[flat_3dim(idx0, idx1, idx2, sz1_1 + sz1_2, sz2)] =
          src[flat_3dim(idx0, idx1_t, idx2, sz1, sz2)];
      }
    }
  }
}

int main(int argc, char **argv)
{
  if (argc != 2 && argc != 6) {
    std::printf("Usage: %s <repeat> [seq_len batch_size beam_size max_nhead]\n", argv[0]);
    return 1;
  }
  int repeat = std::atoi(argv[1]);
  int seq_len = (argc == 6) ? std::atoi(argv[2]) : 1024;
  int batch_size = (argc == 6) ? std::atoi(argv[3]) : 8;
  int beam_size = (argc == 6) ? std::atoi(argv[4]) : 8;
  int max_nhead = (argc == 6) ? std::atoi(argv[5]) : 48;
  if (repeat <= 0 || seq_len <= 1 || batch_size <= 0 || beam_size <= 0 || max_nhead < 6) return 1;
  bool all_ok = true;
  for (int nhead = 6; nhead <= max_nhead; nhead *= 2) {
    std::srand(nhead);
    int hidden_dim = nhead * 128;
    int head_dim = hidden_dim / nhead;
    int sl1 = std::rand() % (seq_len - 1) + 1;
    int sl2 = seq_len - sl1;
    std::printf("\nnum_head = %d\tseq_len = %d\tbatch_size = %d\thidden_dimension = %d\tbeam_size = %d\n",
                nhead, seq_len, batch_size, hidden_dim, beam_size);
    size_t inp1_size = (size_t)batch_size * beam_size * hidden_dim * sl1;
    size_t inp2_size = (size_t)batch_size * beam_size * hidden_dim * sl2;
    size_t outp_size = (size_t)batch_size * beam_size * hidden_dim * seq_len;
    size_t inp1_bytes = inp1_size * sizeof(float);
    size_t inp2_bytes = inp2_size * sizeof(float);
    size_t outp_bytes = outp_size * sizeof(float);
    std::printf("Total device memory usage (GB) = %.2f\n", 2.0 * outp_bytes * 1e-9);
    float *inp1 = (float *)std::malloc(inp1_bytes);
    float *inp2 = (float *)std::malloc(inp2_bytes);
    float *outp = (float *)std::malloc(outp_bytes);
    float *ref = (float *)std::malloc(outp_bytes);
    if (!inp1 || !inp2 || !outp || !ref) return 1;
    for (size_t i = 0; i < inp1_size; i++) inp1[i] = (float)(std::rand() % (int)inp1_size);
    for (size_t i = 0; i < inp2_size; i++) inp2[i] = (float)(std::rand() % (int)inp2_size);
    concat_serial(inp1, inp2, outp, batch_size * beam_size * nhead, head_dim, sl1, sl2);
    concat_reference(inp1, inp2, ref, batch_size * beam_size * nhead, head_dim, sl1, sl2);
    bool ok = std::memcmp(ref, outp, outp_bytes) == 0;
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    if (!ok) all_ok = false;
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; i++)
      concat_serial(inp1, inp2, outp, batch_size * beam_size * nhead, head_dim, sl1, sl2);
    auto end = std::chrono::steady_clock::now();
    long ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    float avg_us = ns * 1e-3f / repeat;
    std::printf("Average kernel execution time: %f (us)\n", avg_us);
    std::printf("Average kernel throughput : %f (GB/s)\n", (float)(2.0 * outp_bytes * 1e-9) / (avg_us * 1e-6f));
    std::free(inp1); std::free(inp2); std::free(outp); std::free(ref);
  }
  return all_ok ? 0 : 1;
}
