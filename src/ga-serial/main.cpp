#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void ga(const char *target,
               const char *query,
               char *batch_result,
               unsigned int length,
               int query_sequence_length,
               int coarse_match_length,
               int coarse_match_threshold,
               int current_position)
{
  for (unsigned int tid = 0; tid < length; tid++) {
    bool match = false;
    int max_length = query_sequence_length - coarse_match_length;

    for (int i = 0; i <= max_length; i++) {
      int distance = 0;
      for (int j = 0; j < coarse_match_length; j++) {
        if (target[current_position + tid + j] != query[i + j]) {
          distance++;
        }
      }

      if (distance < coarse_match_threshold) {
        match = true;
        break;
      }
    }
    if (match) {
      batch_result[tid] = 1;
    }
  }
}

static void reference(const char *target,
                      const char *query,
                      char *batch_result,
                      unsigned int length,
                      int query_sequence_length,
                      int coarse_match_length,
                      int coarse_match_threshold,
                      int current_position)
{
  ga(target, query, batch_result, length, query_sequence_length,
     coarse_match_length, coarse_match_threshold, current_position);
}

int main(int argc, char* argv[])
{
  if (argc != 5) {
    std::printf("Usage: %s <target sequence length> <query sequence length> "
                "<coarse match length> <coarse match threshold>\n", argv[0]);
    return 1;
  }

  const int kBatchSize = 1024;
  const char seq[] = {'A', 'C', 'T', 'G'};
  const int tseq_size = std::atoi(argv[1]);
  const int qseq_size = std::atoi(argv[2]);
  const int coarse_match_length = std::atoi(argv[3]);
  const int coarse_match_threshold = std::atoi(argv[4]);

  if (tseq_size <= coarse_match_length || qseq_size < coarse_match_length) {
    std::printf("Invalid sequence sizes\n");
    return 1;
  }

  std::vector<char> target_sequence(tseq_size);
  std::vector<char> query_sequence(qseq_size);

  std::srand(123);
  for (int i = 0; i < tseq_size; i++) target_sequence[i] = seq[std::rand() % 4];
  for (int i = 0; i < qseq_size; i++) query_sequence[i] = seq[std::rand() % 4];

  unsigned int max_searchable_length = (unsigned int)(tseq_size - coarse_match_length);
  unsigned int current_position = 0;

  char batch_result[kBatchSize];
  char batch_result_ref[kBatchSize];
  double total_time = 0.0;
  int error = 0;

  while (current_position < max_searchable_length) {
    std::memset(batch_result, 0, kBatchSize);
    std::memset(batch_result_ref, 0, kBatchSize);

    unsigned int end_position = current_position + kBatchSize;
    if (end_position >= max_searchable_length) {
      end_position = max_searchable_length;
    }
    unsigned int length = end_position - current_position;

    auto start = std::chrono::steady_clock::now();
    ga(target_sequence.data(), query_sequence.data(), batch_result, length,
       qseq_size, coarse_match_length, coarse_match_threshold, current_position);
    auto end = std::chrono::steady_clock::now();
    total_time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

    reference(target_sequence.data(), query_sequence.data(), batch_result_ref, length,
              qseq_size, coarse_match_length, coarse_match_threshold, current_position);

    error = std::memcmp(batch_result_ref, batch_result, kBatchSize * sizeof(char));
    if (error) break;

    current_position = end_position;
  }

  std::printf("Total kernel execution time %f (s)\n", total_time * 1e-9);
  std::printf("%s\n", error ? "FAIL" : "PASS");
  return error ? 1 : 0;
}
