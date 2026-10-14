/*****************************************************************************
 *
 * MULTIANS - Massively parallel ANS decoding on GPUs
 *
 * released under LGPL-3.0
 *
 * 2017-2019 André Weißenberger
 *
 *****************************************************************************/

#include <cassert>
#include <chrono>
#include <random>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <stdexcept>

#include "multians.h"

// encoder configuration //
#define NUM_SYMBOLS 256
#define NUM_STATES 1024

// seed for PRNG to generate random test data
#define SEED 5

// decoder configuration //

// SUBSEQUENCE_SIZE must be a multiple of 4
#define SUBSEQUENCE_SIZE 4

// number of GPU threads per thread block //
#define THREADS_PER_BLOCK 128

void run(long int input_size) {

  // print column headers
  std::cout << "\u03BB | compressed size (bytes) | ";
  std::cout << std::endl << std::endl;

  auto start = std::chrono::steady_clock::now();

  for(float lambda = 0.1f; lambda < 2.5f; lambda += 0.16) {

    // vectors to record timings
    std::cout << std::left << std::setw(5) << lambda << std::setfill(' ');

    // generate random, exponentially distributed data
    auto dist = ANSTableGenerator::generate_distribution(
        SEED, NUM_SYMBOLS, NUM_STATES,
        [&](double x) {return lambda * exp(-lambda * x);});

    auto random_data = ANSTableGenerator::generate_test_data(
          dist.dist, input_size, NUM_STATES, SEED);

    // create an ANS table, based on the distribution
    auto table = ANSTableGenerator::generate_table(
        dist.prob, dist.dist, nullptr, NUM_SYMBOLS,
        NUM_STATES);

    // derive an encoder table from the ANS table
    auto encoder_table = ANSTableGenerator::generate_encoder_table(table);

    // derive a decoder table from the ANS table
    auto decoder_table = ANSTableGenerator::get_decoder_table(encoder_table);

    // tANS-encode the generated data using the encoder table
    auto input_buffer = ANSEncoder::encode(
        random_data->data(), input_size, encoder_table);

    // allocate buffer for the decoded output
    auto output_buffer = std::make_shared<CUHDOutputBuffer>(input_size);

    // allocate device buffer for compressed input
    size_t compressed_size = input_buffer->get_compressed_size();
    UNIT_TYPE *d_input_buffer = input_buffer->get_compressed_data(); 

    // allocate device buffer for coding table
    std::vector<std::uint32_t> packed_table(decoder_table->get_size());
    for(size_t j=0;j<packed_table.size();++j) {
      const CUHDCodetableItem &item=decoder_table->get()[j];
      packed_table[j]=std::uint32_t(item.next_state) |
        (std::uint32_t(item.symbol)<<16) | (std::uint32_t(item.min_num_bits)<<24);
    }
    std::uint32_t *d_decoder_table = packed_table.data();

    // allocate device buffer for decompressed output
    // copy decompressed output from the GPU to the host system
    SYMBOL_TYPE *d_output_buffer = output_buffer->get_decompressed_data().get();

    size_t num_subseq = SDIV(compressed_size, SUBSEQUENCE_SIZE);
    size_t num_blocks = SDIV(num_subseq, THREADS_PER_BLOCK);

    // allocate device buffer for subsequence synchronization
    // Note the original type is cuhd::CUHDSubsequenceSyncPoint (uint4 is equivalent)
    std::vector<uint4> sync_storage(num_subseq);
    uint4 *d_sync_info = sync_storage.data();

    // allocate device buffer for size of output for each subsequence
    std::vector<std::uint32_t> size_storage(num_subseq);
    std::uint32_t *d_output_sizes = size_storage.data();

    // allocate device buffer for indicating inter-sequence synchronisation
    std::vector<std::uint8_t> seam_storage(num_blocks);
    std::uint8_t *d_sequence_synced = seam_storage.data();

{
    // decode the compressed data on a GPU
    cuhd::CUHDGPUDecoder::decode(
        d_input_buffer, input_buffer->get_compressed_size(),
        d_output_buffer, output_buffer->get_uncompressed_size(),
        d_decoder_table,
        d_sync_info,
        d_output_sizes,
        d_sequence_synced,
        input_buffer->get_first_state(),
        input_buffer->get_first_bit(), 
        decoder_table->get_num_entries(),
        11, 
        SUBSEQUENCE_SIZE, 
        THREADS_PER_BLOCK);
}

    // reverse all bytes
    output_buffer->reverse();

    // check for errors in decompressed data
    if(!cuhd::CUHDUtil::equals(random_data->data(),
          output_buffer->get_decompressed_data().get(), input_size)) {
      std::cout << "********* MISMATCH ************" << std::endl;
      throw std::runtime_error("ANS decoded bytes do not match input");
    }

    // print compressed size (bytes)
    std::cout << std::left << std::setw(10)
      << input_buffer->get_compressed_size() * sizeof(UNIT_TYPE)
      << std::setfill(' ') << std::endl;

  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Total elapsed time " << time * 1e-9f << " (s)\n";
}

int main(int argc, char **argv) {

  // name of the binary file
  const char* bin = argv[0];

  auto print_help = [&]() {
    std::cout << "USAGE: " << bin << "<size of input in megabytes> " << std::endl;
  };

  if(argc != 2) {print_help(); return 1;}

  // input size in MB
  errno=0;
  char *end=nullptr;
  const unsigned long megabytes=std::strtoul(argv[1],&end,10);
  if(errno || argv[1][0]<'0' || argv[1][0]>'9' || !end || *end ||
     !megabytes || megabytes>INT_MAX/(1024*1024)) { print_help(); return 1; }
  const long int size = static_cast<long int>(megabytes)*1024*1024;

  if(size < 1) {
    print_help();
    return 1;
  }

  // SUBSEQUENCE_SIZE must be a multiple of 4
  assert(SUBSEQUENCE_SIZE % 4 == 0);

  // run the test
  try { run(size); }
  catch(const std::exception &e) { std::cerr << "ANS error: " << e.what() << '\n'; return 1; }

  return 0;
}

