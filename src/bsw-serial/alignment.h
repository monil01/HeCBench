#ifndef BSW_SERIAL_ALIGNMENT_H
#define BSW_SERIAL_ALIGNMENT_H
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>
#include "blosum.h"

struct EndPoint { int16_t score = 0, ref = 0, query = 0; };
struct Alignment { int16_t score = 0, ref_begin = 0, ref_end = 0, query_begin = 0, query_end = 0; };
struct Candidate { int16_t score = 0, row = 0, col = 0; };

inline Candidate combine_max(Candidate own, Candidate other, bool inverse) {
    if (other.score > own.score || (other.score == own.score &&
        (inverse ? other.col > own.col : other.row < own.row))) return other;
    return own;
}

// Preserve the CUDA two-level 32-lane shuffle tree, including its secondary
// forward tie ordering. A simple ascending-column max is not equivalent.
inline Candidate reduce_warp(Candidate lanes[32], bool inverse) {
    for (int offset = 16; offset > 0; offset /= 2) {
        Candidate previous[32];
        for (int lane = 0; lane < 32; ++lane) previous[lane] = lanes[lane];
        for (int lane = 0; lane + offset < 32; ++lane)
            lanes[lane] = combine_max(previous[lane], previous[lane + offset], inverse);
    }
    return lanes[0];
}

inline int16_t narrow_score(int value) {
    const uint16_t bits = uint16_t(value);
    return bits <= 32767 ? int16_t(bits) : int16_t(int(bits) - 65536);
}

inline std::vector<uint8_t> encode_sequence(const std::string& sequence) {
    std::vector<uint8_t> result(sequence.size());
    for (size_t i = 0; i < sequence.size(); ++i) result[i] = encode_amino(uint8_t(sequence[i]));
    return result;
}

// Forward/reverse Smith-Waterman pass. CUDA assigns one lane to each short
// sequence column; each lane retains its first strict score maximum. The
// row-major host recurrence uses the same H/E/F neighbors and short casts.
inline EndPoint alignment_pass(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& query,
                               int ref_length, int query_length, bool inverse) {
    if (!ref_length || !query_length) return {};
    const bool ref_shorter = ref_length < query_length;
    const auto& longer = ref_shorter ? query : ref;
    const auto& shorter = ref_shorter ? ref : query;
    const int rows = std::max(ref_length, query_length), cols = std::min(ref_length, query_length);
    if (cols > 1024) throw std::runtime_error("Short sequence exceeds CUDA 1024-lane contract");
    std::vector<int16_t> previous(cols + 1, 0), current(cols + 1, 0), vertical(cols + 1, 0);
    std::vector<int16_t> column_score(cols + 1, 0), column_row(cols + 1, 0), column_col(cols + 1, 0);
    for (int i = 1; i <= rows; ++i) {
        current[0] = 0;
        int16_t horizontal = 0;
        const uint8_t a = longer[inverse ? rows - i : i - 1];
        for (int j = 1; j <= cols; ++j) {
            vertical[j] = std::max(narrow_score(vertical[j] - 1), narrow_score(previous[j] - 6));
            horizontal = j == 1 ? 0 : std::max(narrow_score(horizontal - 1), narrow_score(current[j - 1] - 6));
            const uint8_t b = shorter[inverse ? cols - j : j - 1];
            const int16_t diagonal = narrow_score(previous[j - 1] + blosum62[a][b]);
            current[j] = std::max(int16_t(0), std::max(diagonal, std::max(vertical[j], horizontal)));
            if (current[j] > column_score[j]) {
                column_score[j] = current[j];
                column_row[j] = int16_t(inverse ? rows - i : i);
                column_col[j] = int16_t(inverse ? cols - j : j);
            }
        }
        previous.swap(current);
    }
    Candidate warps[32]{};
    for (int warp = 0; warp < (cols + 31) / 32; ++warp) {
        Candidate lanes[32]{};
        for (int lane = 0; lane < 32; ++lane) {
            const int j = warp * 32 + lane + 1;
            if (j <= cols) lanes[lane] = {column_score[j], column_row[j], column_col[j]};
        }
        warps[warp] = reduce_warp(lanes, inverse);
    }
    const Candidate best = reduce_warp(warps, inverse);
    return ref_shorter ? EndPoint{best.score, best.col, best.row} : EndPoint{best.score, best.row, best.col};
}

inline Alignment align_pair(const std::vector<uint8_t>& ref, const std::vector<uint8_t>& query) {
    const EndPoint end = alignment_pass(ref, query, int(ref.size()), int(query.size()), false);
    const EndPoint begin = alignment_pass(ref, query, end.ref, end.query, true);
    return {end.score, begin.ref, end.ref, begin.query, end.query};
}
#endif
