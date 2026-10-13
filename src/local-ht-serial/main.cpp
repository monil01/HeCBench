#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::steady_clock;
struct Read { std::string seq, quals; };
struct Contig {
    int32_t cid;
    std::string seq;
    double depth;
    std::vector<Read> left, right;
};
struct Votes {
    std::array<uint32_t,4> low{}, high{};
    char ext = 'X';
};
struct Base { char base; uint32_t high, votes, rating; };
struct Packed {
    std::string seq, quals;
    std::vector<int> lengths;
};
static Packed pack(const std::vector<Read>& reads) {
    Packed p;
    for (const auto& r : reads) {
        p.seq += r.seq; p.quals += r.quals;
        p.lengths.push_back(int(r.seq.size()));
    }
    return p;
}

static int base_index(char b) {
    switch (b) { case 'A': return 0; case 'C': return 1;
                 case 'G': return 2; case 'T': return 3; default: return -1; }
}
static std::string revcomp(const std::string& s) {
    std::string result;
    result.reserve(s.size());
    for (auto p = s.rbegin(); p != s.rend(); ++p) {
        const int i = base_index(*p);
        result += i < 0 ? 'N' : "TGCA"[i];
    }
    return result;
}
static uint32_t rating(uint32_t n, uint32_t high, int depth) {
    const double viable = std::max(0.2 * depth, 2.0);
    const double expected = std::max(0.3 * depth, 2.0);
    if (n == 0) return 0;
    if (n == 1) return 1;
    if (n < viable) return 2;
    if (expected > n && n >= viable && high < viable) return 3;
    if (expected > n && n >= viable && high >= viable) return 4;
    if (n >= expected && high < viable) return 5;
    if (n >= expected && viable < high && high < expected) return 6;
    return 7;
}
static bool better(const Base& a, const Base& b) {
    if (a.rating != b.rating) return a.rating > b.rating;
    if (a.high != b.high) return a.high > b.high;
    if (a.votes != b.votes) return a.votes > b.votes;
    return true;
}
static void set_extension(Votes& v, int depth) {
    Base b[4];
    for (int i = 0; i < 4; ++i)
        b[i] = {"ACGT"[i], v.high[i], v.low[i], rating(v.low[i], v.high[i], depth)};
    // Preserve the source's pairwise sort, including equal-value tie behavior.
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (better(b[i], b[j])) std::swap(b[i], b[j]);
    const uint32_t top = b[0].rating, runner = b[1].rating;
    if (top > 0) {
        if (top <= 3) { if (runner == 0) v.ext = b[0].base; }
        else if (top < 6) { if (runner < 3) v.ext = b[0].base; }
        else if (top == 6) { if (runner < 4) v.ext = b[0].base; }
        else if (runner < 7) v.ext = b[0].base;
        else if (b[2].rating == 7 || b[0].votes == b[1].votes) v.ext = 'F';
        else v.ext = b[0].votes > b[1].votes ? b[0].base : b[1].base;
    }
}

static std::string extend(const std::string& seq, const Packed& reads,
                          double depth, int initial_k) {
    constexpr int max_walk = 121 + 2 * 246;
    std::string longest;
    // The CUDA count_mers advances its packed read pointer only for reads
    // whose length is >= k. Keep that observable behavior for mixed lengths.
    int shift = 0;
    for (int k = initial_k; k >= 21 && k <= std::min(121, int(seq.size())); k += shift) {
        std::unordered_map<std::string,Votes> table;
        size_t offset = 0;
        for (const int len : reads.lengths) {
            if (k > len) continue;
            for (int start = 0; start < len - k; ++start) {
                Votes& v = table[reads.seq.substr(offset + start, k)];
                const size_t pos = offset + start + k;
                const int b = base_index(reads.seq[pos]);
                if (b < 0) continue;
                const int q = int(reads.quals[pos]) - 33;
                if (q >= 10) ++v.low[b];
                if (q >= 20) ++v.high[b];
            }
            offset += len;
        }
        // set_ext takes int in the original, truncating the double depth.
        for (auto& entry : table) set_extension(entry.second, int(depth));
        std::unordered_set<std::string> visited;
        std::string mer = seq.substr(seq.size() - k), walk;
        char reason = 'X';
        for (int step = 0; step < max_walk; ++step) {
            if (!visited.insert(mer).second) { reason = 'R'; break; }
            auto entry = table.find(mer);
            if (entry == table.end()) { reason = 'X'; break; }
            char ext = entry->second.ext;
            if (ext == 'X' || ext == 'F') { reason = ext; break; }
            mer.erase(0, 1);
            mer += ext;
            walk += ext;
        }
        if (walk.size() > longest.size()) longest = walk;
        if (reason == 'X') {
            if (shift == 8) break;
            shift = -8;
        } else {
            if (shift == -8) break;
            shift = 8;
        }
    }
    return longest;
}

static std::vector<Contig> load(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("Cannot open input: " + path);
    std::vector<Contig> data;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream ss(line);
        Contig c;
        int l, r;
        if (!(ss >> c.cid >> c.seq >> c.depth >> l >> r) || l < 0 || r < 0)
            throw std::runtime_error("Invalid contig record");
        for (int side = 0; side < 2; ++side) {
            for (int i = 0; i < (side == 0 ? l : r); ++i) {
                Read read;
                std::string id;
                if (!(ss >> id >> read.seq >> read.quals) || read.seq.size() != read.quals.size())
                    throw std::runtime_error("Invalid read record");
                (side == 0 ? c.left : c.right).push_back(read);
            }
        }
        data.push_back(std::move(c));
    }
    return data;
}
int main(int argc, char** argv) {
    if (argc != 4) {
        std::cout << "argc:" << argc << "\nUsage:\n./main ../local-ht-cuda/locassm_data/localassm_extend_7-21.dat 21 ./out_file.dat\n";
        return 0;
    }
    try {
        const int k = std::stoi(argv[2]);
        auto data = load(argv[1]);
        std::ofstream out(argv[3]);
        if (!out) throw std::runtime_error("Cannot open output");
        size_t max_r = 0;
        for (const auto& c : data) max_r = std::max(max_r, c.right.size());
        std::cout << "inside max:\n" << max_r << '\n';
        const auto overall = Clock::now();
        std::vector<size_t> groups[3];
        for (size_t i = 0; i < data.size(); ++i) {
            const size_t n = std::max(data[i].left.size(), data[i].right.size());
            groups[n == 0 ? 0 : n < 10 ? 1 : 2].push_back(i);
        }
        std::cout << "zeroes, count:\n" << groups[0].size() << '\n';
        const auto file_start = Clock::now();
        for (size_t i : groups[0]) out << data[i].cid << ' ' << data[i].seq << std::endl;
        std::cout << "zeroes file write time:\n" << std::chrono::duration<double>(Clock::now()-file_start).count() << '\n';
        for (int group = 1; group < 3; ++group) {
            std::cout << (group == 1 ? "mids calling\nmids count:\n" : "outliers calling\noutliers count:\n") << groups[group].size() << '\n';
            // Only counting/rating/walking is timed; stitching and I/O follow.
            std::vector<std::string> left, right;
            double kernel_time = 0;
            for (size_t i : groups[group]) {
                const auto& c = data[i];
                const auto rc = revcomp(c.seq);
                const auto r = pack(c.right), l = pack(c.left);
                auto start = Clock::now();
                auto rwalk = extend(c.seq, r, c.depth, k);
                auto lwalk = extend(rc, l, c.depth, k);
                kernel_time += std::chrono::duration<double>(Clock::now()-start).count();
                right.push_back(std::move(rwalk));
                left.push_back(std::move(lwalk));
            }
            std::cerr << "Total Kernel Time (s):" << kernel_time << '\n';
            for (size_t j = 0; j < groups[group].size(); ++j) {
                const auto& c = data[groups[group][j]];
                out << c.cid << ' ' << revcomp(left[j]) << c.seq << right[j] << std::endl;
            }
        }
        std::cout << "Total Time including file write:\n" << std::chrono::duration<double>(Clock::now()-overall).count() << '\n';
        if (!out) throw std::runtime_error("Output write failed");
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
    return 0;
}
