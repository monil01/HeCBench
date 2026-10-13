#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include "alignment.h"

static bool read_sequences(const std::string& filename, const char* role,
                           std::vector<std::string>& sequences) {
    std::ifstream input(filename);
    if (!input) { std::cerr << "Error opening the " << role << " file " << filename << '\n'; return false; }
    std::string line;
    while (std::getline(input, line)) {
        if (!line.empty() && line[0] == '>') continue;
        // Preserve the source one-sequence-per-non-header-line contract.
        if (line.empty()) throw std::runtime_error("Empty sequence line is outside the CUDA nonzero-block input contract");
        if (line.size() > 32767) throw std::runtime_error("Sequence exceeds signed-short coordinate range");
        sequences.push_back(line);
    }
    if (input.bad()) throw std::runtime_error("Error reading sequence file");
    return true;
}

int main(int argc, char** argv) {
    if (argc != 4) { std::cerr << "Usage: " << argv[0] << " <reference.fasta> <query.fasta> <output>\n"; return 1; }
    try {
        std::vector<std::string> refs, queries;
        if (!read_sequences(argv[1], "reference", refs) || !read_sequences(argv[2], "query", queries)) return 1;
        if (refs.empty() || refs.size() != queries.size()) throw std::runtime_error("Expected equal, nonzero reference/query sequence counts");
        size_t max_ref = 0, max_query = 0;
        for (const auto& s : refs) max_ref = std::max(max_ref, s.size());
        for (const auto& s : queries) max_query = std::max(max_query, s.size());
        if (std::min(max_ref, max_query) > 1024) throw std::runtime_error("Global column capacity exceeds CUDA 1024-lane contract");
        const size_t count = refs.size();
        const size_t iterations = count > 20000 ? size_t(std::ceil(float(count) / 20000.0f)) : 1;
        const size_t per_iteration = count / iterations, leftovers = count % iterations;
        std::vector<Alignment> results(count);
        std::cout << "Number of loop iterations: " << iterations << std::endl;
        const auto start = std::chrono::steady_clock::now();
        for (size_t batch = 0; batch < iterations; ++batch) {
            const size_t first = batch * per_iteration;
            const size_t launched = per_iteration + (batch + 1 == iterations ? leftovers : 0);
            // Source setup/packing and metadata are inside the loop timer.
            std::vector<std::vector<uint8_t>> a(launched), b(launched);
            for (size_t i = 0; i < launched; ++i) {
                a[i] = encode_sequence(refs[first + i]); b[i] = encode_sequence(queries[first + i]);
            }
            const size_t min_size = std::min(max_ref, max_query);
            const size_t scratch = 3 * (min_size + 1) * sizeof(int16_t);
            const size_t source_shared_bytes = scratch + 4 + (4 - scratch % 4);
            std::cout << "Shared memory bytes: " << source_shared_bytes << '\n'
                      << "sequences per stream (serial batch size): " << launched << '\n'
                      << "minSize (serial column capacity): " << min_size << std::endl;
            // Entire forward stage, then entire reverse stage, as in CUDA.
            for (size_t i = 0; i < launched; ++i) {
                const EndPoint end = alignment_pass(a[i], b[i], int(a[i].size()), int(b[i].size()), false);
                results[first + i].score = end.score;
                results[first + i].ref_end = end.ref; results[first + i].query_end = end.query;
            }
            for (size_t i = 0; i < launched; ++i) {
                Alignment& result = results[first + i];
                const EndPoint begin = alignment_pass(a[i], b[i], result.ref_end, result.query_end, true);
                result.ref_begin = begin.ref; result.query_begin = begin.query;
            }
        }
        const auto finish = std::chrono::steady_clock::now();
        const double seconds = std::chrono::duration<double>(finish - start).count();
        std::cout << "Total Alignments:" << count << '\n' << "Max Reference Size:" << max_ref << '\n'
                  << "Max Query Size:" << max_query << '\n' << "Total loop iteration time (seconds):" << seconds << '\n';
        std::ofstream output(argv[3]);
        if (!output) { std::cerr << "Error opening the result file " << argv[3] << '\n'; return 1; }
        for (const Alignment& r : results)
            output << r.score << '\t' << r.ref_begin << '\t' << int(r.ref_end) - 1 << '\t'
                   << r.query_begin << '\t' << int(r.query_end) - 1 << '\n';
        output.close();
        if (!output) throw std::runtime_error("Error writing result file");
        uint64_t total_cells = 0;
        for (size_t i = 0; i < count; ++i) total_cells += uint64_t(refs[i].size()) * queries[i].size();
        std::cout << "Total Cells:" << total_cells << std::endl;
        return 0;
    } catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
