#include <chrono>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <cstdlib>
#include <new>

static void *allocate_bytes(size_t count, size_t size, bool zero = false) {
  if (count > SIZE_MAX / size) throw std::overflow_error("Sequence allocation overflow");
  void *ptr = zero ? calloc(count, size) : malloc(count * size);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}
#include "utils.h"
#include "kernels.cpp"

int main(int argc, char **argv) {
  Option option;
  checkOption(argc, argv, option);
  std::vector<Read> reads;
  bool fail = readFile(reads, option);
  if (fail) return 1;

  if (reads.size() > INT_MAX / 4) {
    std::cerr << "Too many FASTA reads\n";
    return 1;
  }
  int readsCount = reads.size();
  int *h_lengths = nullptr;
  long *h_offsets = nullptr;
  unsigned int *h_compressed = nullptr;
  int *h_gaps = nullptr;
  unsigned short *h_indexs = nullptr;
  long *h_words = nullptr;
  unsigned short *h_orders = nullptr;
  int *h_magicBase = nullptr;
  int *h_cluster = nullptr;
  unsigned short *h_table = nullptr;
  int *h_wordCutoff = nullptr;
  char *h_reads = nullptr;
  try {

  h_lengths = (int*) allocate_bytes(readsCount, sizeof(int));
  h_offsets = (long*) allocate_bytes(1 + readsCount, sizeof(long));

  h_offsets[0] = 0;
  for (int i = 0; i < readsCount; i++) {  // copy data for lengths and offsets
    int length = reads[i].data.size();
    h_lengths[i] = length;
    h_offsets[i+1] = h_offsets[i] + length/16*16+16;
  }

  long total_length = h_offsets[readsCount];
  if (total_length > INT_MAX) {
    std::cerr << "FASTA exceeds source index range\n";
    free(h_lengths); free(h_offsets);
    return 1;
  }

  h_reads = (char*) allocate_bytes(total_length, sizeof(char), true);
  for (int i = 0; i < readsCount; i++) {  // copy data for reads
    memcpy(&h_reads[h_offsets[i]], reads[i].data.c_str(), h_lengths[i]*sizeof(char));
  }

  auto t1 = std::chrono::steady_clock::now();

  h_compressed = (unsigned int*) allocate_bytes(total_length / 16, sizeof(int));

  h_gaps = (int*) allocate_bytes(readsCount, sizeof(int));

  h_indexs = (unsigned short*) allocate_bytes(total_length, sizeof(unsigned short));
  h_words = (long*) allocate_bytes(readsCount, sizeof(long));

  h_orders = (unsigned short*) allocate_bytes(total_length, sizeof(unsigned short));

  h_magicBase = (int*) allocate_bytes(readsCount * 4, sizeof(int));

  h_cluster = (int*) allocate_bytes(readsCount, sizeof(int));
  for (int i = 0; i < readsCount; i++) {
    h_cluster[i] = -1;
  }

  h_table = (unsigned short*) allocate_bytes(65536, sizeof(unsigned short));
  memset(h_table, 0, 65536*sizeof(unsigned short));  // fill zero

  h_wordCutoff = (int*) allocate_bytes(readsCount, sizeof(int));

{
  kernel_baseToNumber(h_reads, total_length);

  kernel_compressData(
      h_lengths,
      h_offsets, 
      h_reads, 
      h_compressed, 
      h_gaps, 
      readsCount);

  //createIndex(data, option);

  int wordLength = option.wordLength;


  switch (wordLength) {
    case 4:
      kernel_createIndex4(
          h_reads, 
          h_lengths,
          h_offsets, 
          h_indexs,
          h_orders,
          h_words, 
          h_magicBase, 
          readsCount);
      break;
    case 5:
      kernel_createIndex5(
          h_reads, 
          h_lengths,
          h_offsets, 
          h_indexs,
          h_orders,
          h_words, 
          h_magicBase, 
          readsCount);
      break;
    case 6:
      kernel_createIndex6(
          h_reads, 
          h_lengths,
          h_offsets, 
          h_indexs,
          h_orders,
          h_words, 
          h_magicBase, 
          readsCount);
      break;
    case 7:
      kernel_createIndex7(
          h_reads, 
          h_lengths,
          h_offsets, 
          h_indexs,
          h_orders,
          h_words, 
          h_magicBase, 
          readsCount);
      break;
  }

  // createCutoff(data, option);
  float threshold = option.threshold;

  kernel_createCutoff(
      threshold, 
      wordLength, 
      h_lengths,
      h_words,
      h_wordCutoff,
      readsCount);

  // sortIndex(data);

  for (int i = 0; i< readsCount; i++) {
    int start = h_offsets[i];
    int length = h_words[i];
    std::sort(&h_indexs[start], &h_indexs[start]+length);
  }

  // mergeIndex(data);

  kernel_mergeIndex(
      h_offsets, 
      h_indexs, 
      h_orders,
      h_words, 
      readsCount);

  int r = -1; // a shorthand for representative

  while (r < readsCount) {  // clustering

    updateRepresentative(h_cluster, &r, readsCount);  // update representative
    if (r >= readsCount-1) {  // complete
      break;
    }
    //std::cout << r << "/" << readsCount << std::endl;

    kernel_makeTable(
        h_offsets, 
        h_indexs,
        h_orders,
        h_words,
        h_table,
        r);

    kernel_magic(
        threshold,
        h_lengths,
        h_magicBase,
        h_cluster,
        r,
        readsCount);

    kernel_filter(
        threshold, 
        wordLength, 
        h_lengths,
        h_offsets, 
        h_indexs,
        h_orders,
        h_words,
        h_wordCutoff,
        h_cluster,
        h_table,
        readsCount);

    kernel_align(
        threshold, 
        h_lengths, 
        h_offsets,
        h_compressed, 
        h_gaps, 
        r,
        h_cluster, 
        readsCount);

    kernel_cleanTable(
        h_offsets, 
        h_indexs,
        h_orders,
        h_words,
        h_table,
        r);
  }

  auto t2 = std::chrono::steady_clock::now();
  double total_time = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();
  printf("Serial processing time %lf secs \n", total_time / 1.0e6);
} // #pragma

  std::ofstream file(option.outputFile.c_str());
  if (!file) {
    std::cerr << "Failed to open output file " << option.outputFile << ". Exit\n";
    free(h_lengths); free(h_offsets); free(h_reads); free(h_compressed);
    free(h_gaps); free(h_indexs); free(h_words); free(h_orders); free(h_magicBase);
    free(h_cluster); free(h_table); free(h_wordCutoff);
    return 1;
  }
  int sum = 0;
  for (int i = 0; i < readsCount; i++) {
    if (h_cluster[i] == i) {
      file << reads[i].name << std::endl;
      file << reads[i].data << std::endl;
      sum++;
    }
  }
  const bool outputGood = file.good();
  file.close();

  std::cout << "cluster count: " << sum << std::endl;
  free(h_lengths);
  free(h_offsets);
  free(h_reads);
  free(h_indexs);
  free(h_words);
  free(h_cluster);
  free(h_table);
  free(h_compressed);
  free(h_gaps);
  free(h_orders);
  free(h_magicBase);
  free(h_wordCutoff);

  return outputGood && !file.fail() ? 0 : 1;
  } catch (const std::exception &error) {
    std::cerr << "Sequence allocation failed: " << error.what() << '\n';
    free(h_lengths); free(h_offsets); free(h_reads); free(h_compressed);
    free(h_gaps); free(h_indexs); free(h_words); free(h_orders); free(h_magicBase);
    free(h_cluster); free(h_table); free(h_wordCutoff);
    return 1;
  }

}
