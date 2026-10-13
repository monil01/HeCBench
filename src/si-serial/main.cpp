// Serial translation of si-cuda/src/main.cu (GPL-3.0).
#include "common.hpp"
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>

struct Tile { size_t start, length; };
struct Run { Tile a, b; bool self; };

static std::string bytes(size_t n) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(3);
    if (n >= 1073741824) s << n / 1073741824.0 << " GB";
    else if (n >= 1048576) s << n / 1048576.0 << " MB";
    else if (n >= 1024) s << n / 1024.0 << " KB";
    else s << n << " bytes";
    return s.str();
}

static std::string center(const std::string& s, size_t width) {
    size_t pad = width > s.size() ? width - s.size() : 0;
    return std::string(pad / 2, ' ') + s + std::string(pad - pad / 2, ' ');
}
static void border(const std::string& title, bool bottom = false) {
    size_t pad = 51 > title.size() ? 51 - title.size() : 0;
    std::cout << (bottom ? "└" : "┌");
    for (size_t i = 0; i < pad / 2; ++i) std::cout << "─";
    std::cout << title;
    for (size_t i = pad / 2; i < pad; ++i) std::cout << "─";
    std::cout << (bottom ? "┘\n" : "┐\n");
}
static void row(const std::string& a, const std::string& b) {
    std::cout << "│" << center(a, 25) << '|' << center(b, 25) << "│\n";
}

int main(int argc, char** argv) {
    try {
        border("");
        std::cout << "│" << center("CPU Matrix multiplication set intersection", 51) << "|\n";
        border("", true);
        std::string input, output;
        unsigned int requestedPartition = 10000;
        bool check = false;
        for (int i = 1; i < argc; ++i) {
            std::string name = argv[i];
            if (name == "--help") {
                std::cout << "--input PATH --output PATH --partition N (default 10000)\n"
                             "--check: independently check all tile entries after timing\n";
                return 0;
            }
            if (name == "--check") { check = true; continue; }
            std::string value = optionValue(i, argc, argv, name);
            if (name == "--input") input = value;
            else if (name == "--output") output = value;
            else if (name == "--partition") requestedPartition = unsignedOption(value);
            else throw std::runtime_error("Unknown option: " + name);
        }
        if (input.empty()) {
            std::cout << "No input dataset given! Exiting...\n";
            return 1;
        }
        if (!requestedPartition) throw std::runtime_error("Partition must be positive");
        Dataset d = readDataset(input);
        border("Dataset characteristics");
        row("Cardinality", std::to_string(d.cardinality));
        row("Universe", std::to_string(d.universe));
        row("Total elements", std::to_string(d.totalElements));
        border("", true);
        size_t universe = static_cast<size_t>(d.universe) + 1;
        size_t partition = std::min(d.cardinality, requestedPartition);
        std::vector<Tile> tiles;
        for (size_t start = 0; start < d.cardinality; start += partition)
            tiles.push_back({start, std::min(partition, d.cardinality - start)});
        std::vector<Run> runs;
        for (size_t i = 0; i < tiles.size(); ++i)
            for (size_t j = i; j < tiles.size(); ++j)
                runs.push_back({tiles[i], tiles[j], i == j});
        size_t combinations = product(partition, partition);
        size_t matrixSize = product(universe, partition);
        size_t countSize = product(runs.size(), combinations);
        border("Launch info");
        row("Partition", std::to_string(partition));
        row("CPU invocations", std::to_string(runs.size()));
        row("Required memory (Output)", bytes(product(countSize, sizeof(float))));
        row("Required memory (CPU)", bytes(product(matrixSize, 8) + product(combinations, 4)));
        border("", true);
        std::vector<float> counts(countSize, 0.0f);
        std::vector<float> a(matrixSize, 0.0f), b(matrixSize, 0.0f);
        auto begin = std::chrono::steady_clock::now();
        size_t iter = 0;
        for (size_t ti = 0; ti < tiles.size(); ++ti) {
            const Tile& A = tiles[ti];
            for (size_t i = 0; i < A.length; ++i) {
                size_t set = A.start + i;
                for (size_t p = d.offsets[set]; p < d.offsets[set] + d.sizes[set]; ++p)
                    a[i * universe + d.elements[p]] = 1.0f;
            }
            for (size_t tj = ti; tj < tiles.size(); ++tj, ++iter) {
                const Tile& B = tiles[tj];
                for (size_t j = 0; j < B.length; ++j) {
                    size_t set = B.start + j;
                    for (size_t p = d.offsets[set]; p < d.offsets[set] + d.sizes[set]; ++p)
                        b[d.elements[p] * partition + j] = 1.0f;
                }
                // Column-major SGEMM expressed as serial i,k,j loops. Each
                // count receives FP32 products in ascending universe order.
                // Use partition for both populated and output strides, fixing
                // the CUDA partial-final-tile leading-dimension mismatch.
                float* c = counts.data() + iter * combinations;
                for (size_t i = 0; i < A.length; ++i)
                    for (size_t k = 0; k < universe; ++k)
                        for (size_t j = 0; j < B.length; ++j)
                            c[i * partition + j] += a[i * universe + k] * b[k * partition + j];
                std::fill(b.begin(), b.end(), 0.0f);
            }
            std::fill(a.begin(), a.end(), 0.0f);
        }
        auto end = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(end - begin).count();
        border("Host Timings (in ms)");
        row("CPU computation", std::to_string(ms));
        border("", true);
        row("Total", std::to_string(ms));
        border("", true);
        if (check) {
            // Independent sorted-set merge, not another matrix multiplication.
            std::vector<std::vector<unsigned int>> sets(d.cardinality);
            for (size_t i = 0; i < sets.size(); ++i) {
                sets[i].assign(d.elements.begin() + d.offsets[i],
                               d.elements.begin() + d.offsets[i] + d.sizes[i]);
                std::sort(sets[i].begin(), sets[i].end());
                sets[i].erase(std::unique(sets[i].begin(), sets[i].end()), sets[i].end());
            }
            size_t checked = 0;
            for (size_t r = 0; r < runs.size(); ++r)
                for (size_t i = 0; i < runs[r].a.length; ++i)
                    for (size_t j = 0; j < runs[r].b.length; ++j) {
                        const auto& x = sets[runs[r].a.start + i];
                        const auto& y = sets[runs[r].b.start + j];
                        size_t p = 0, q = 0, expected = 0;
                        while (p < x.size() && q < y.size()) {
                            if (x[p] < y[q]) ++p;
                            else if (y[q] < x[p]) ++q;
                            else { ++expected; ++p; ++q; }
                        }
                        float actual = counts[r * combinations + i * partition + j];
                        if (actual != static_cast<float>(expected)) {
                            std::cerr << "FAIL: intersection (" << runs[r].a.start + i + 1
                                      << ',' << runs[r].b.start + j + 1 << "): "
                                      << actual << " != " << expected << '\n';
                            return 1;
                        }
                        ++checked;
                    }
            std::cout << "PASS: independently checked " << checked << " tile entries\n";
        }
        if (!output.empty()) {
            std::cout << "Writing result to file " << output << '\n';
            std::ofstream file(output);
            if (!file) throw std::runtime_error("Cannot open output: " + output);
            file << std::setprecision(9);
            for (size_t r = 0; r < runs.size(); ++r) {
                const Run& run = runs[r];
                for (size_t i = 0; i < run.a.length; ++i)
                    for (size_t j = run.self ? i + 1 : 0; j < run.b.length; ++j)
                        file << '(' << run.a.start + i + 1 << ',' << run.b.start + j + 1
                             << "): " << counts[r * combinations + i * partition + j] << '\n';
            }
            file.close();
            if (!file) throw std::runtime_error("Failed writing output: " + output);
            std::cout << "Finished\n";
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
