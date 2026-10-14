#pragma once
// Independent expanded-H graph and direct exclusion-min CPU decoder.
// Does not use production compact matrices, two-min kernels, or decode calls.
#include <vector>
#include <algorithm>
#include <cmath>

struct ReferenceGraph {
  std::vector<std::vector<int>> check_columns;
  std::vector<std::vector<int>> check_edges;
  std::vector<std::vector<int>> variable_edges;
  std::vector<int> edge_check, edge_column;
};

static ReferenceGraph expanded_graph() {
  ReferenceGraph graph;
  graph.check_columns.resize(ROW);
  graph.check_edges.resize(ROW);
  graph.variable_edges.resize(COL);
  for (int check = 0; check < ROW; ++check)
    for (int block = 0; block < BLK_COL; ++block) {
      int shift = h_base[check / Z][block];
      if (shift < 0) continue;
      int variable = block * Z + (check % Z + shift) % Z;
      int edge = graph.edge_check.size();
      graph.edge_check.push_back(check);
      graph.edge_column.push_back(variable);
      graph.check_columns[check].push_back(variable);
      graph.check_edges[check].push_back(edge);
      graph.variable_edges[variable].push_back(edge);
    }
  return graph;
}

static int independent_syndrome(const int *code) {
  int failures = 0;
  for (int row = 0; row < ROW; ++row) {
    int parity = 0;
    for (int column = 0; column < COL; ++column) {
      int shift = h_base[row / Z][column / Z];
      if (shift >= 0 && column % Z == (row % Z + shift) % Z)
        parity ^= code[column] & 1;
    }
    failures += parity;
  }
  return failures;
}

// GF(2) solve for the parity portion, independent of the specialized encoder.
// Scalar integer xor operations, not SIMD/vector intrinsics.
static std::vector<int> independently_encode(const int *information) {
  const int parity_bits = CODEWORD_LEN - INFO_LEN;
  const int words = (parity_bits + 1 + 63) / 64;
  std::vector<unsigned long long> rows(ROW * words);
  for (int r = 0; r < ROW; ++r) {
    int rhs = 0;
    for (int c = 0; c < BLK_COL; ++c) {
      int shift = h_base[r / Z][c];
      if (shift < 0) continue;
      int column = c * Z + (r % Z + shift) % Z;
      if (column < INFO_LEN) rhs ^= information[column] & 1;
      else {
        int p = column - INFO_LEN;
        rows[r * words + p / 64] ^= 1ULL << (p % 64);
      }
    }
    if (rhs) rows[r * words + parity_bits / 64] ^= 1ULL << (parity_bits % 64);
  }
  for (int pivot = 0; pivot < parity_bits; ++pivot) {
    int selected = pivot;
    while (selected < ROW && !(rows[selected * words + pivot / 64] & (1ULL << (pivot % 64)))) ++selected;
    if (selected == ROW) return {};
    for (int word = 0; word < words; ++word)
      std::swap(rows[pivot * words + word], rows[selected * words + word]);
    for (int r = 0; r < ROW; ++r)
      if (r != pivot && (rows[r * words + pivot / 64] & (1ULL << (pivot % 64))))
        for (int word = 0; word < words; ++word)
          rows[r * words + word] ^= rows[pivot * words + word];
  }
  std::vector<int> code(CODEWORD_LEN);
  for (int i = 0; i < INFO_LEN; ++i) code[i] = information[i];
  for (int i = 0; i < parity_bits; ++i)
    code[INFO_LEN + i] = (rows[i * words + parity_bits / 64] >> (parity_bits % 64)) & 1;
  return code;
}

static float exclusion_message(const float *incoming, int degree, int omitted) {
  float magnitude = 1000.0f;
  float sign = 1.0f;
  for (int i = 0; i < degree; ++i)
    if (i != omitted) {
      magnitude = std::min(magnitude, std::fabs(incoming[i]));
      if (incoming[i] < 0) sign = -sign;
    }
  return 0.75f * sign * magnitude;
}

struct ReferenceState {
  std::vector<float> app, R, delta;
  std::vector<int> decisions;
};

static void reference_check_phase(const ReferenceGraph &graph,
                                  ReferenceState &state, bool first) {
  int edges = graph.edge_check.size();
  int frames = state.app.size() / COL;
  for (int f = 0; f < frames; ++f)
    for (int check = 0; check < ROW; ++check) {
      float incoming[NON_EMPTY_ELMENT], previous[NON_EMPTY_ELMENT];
      int degree = graph.check_edges[check].size();
      for (int i = 0; i < degree; ++i) {
        int edge = graph.check_edges[check][i];
        previous[i] = first ? 0.f : state.R[f * edges + edge];
        incoming[i] = state.app[f * COL + graph.edge_column[edge]] - previous[i];
      }
      for (int i = 0; i < degree; ++i) {
        int edge = graph.check_edges[check][i];
        float message = exclusion_message(incoming, degree, i);
        state.R[f * edges + edge] = message;
        state.delta[f * edges + edge] = first ? message : message - previous[i];
      }
    }
}

static void reference_variable_phase(const ReferenceGraph &graph,
                                     ReferenceState &state, bool last) {
  int edges = graph.edge_check.size();
  int frames = state.app.size() / COL;
  for (int f = 0; f < frames; ++f)
    for (int variable = 0; variable < COL; ++variable) {
      float posterior = state.app[f * COL + variable];
      for (int edge : graph.variable_edges[variable])
        posterior = posterior + state.delta[f * edges + edge];
      if (last) state.decisions[f * COL + variable] = posterior > 0 ? 0 : 1;
      else state.app[f * COL + variable] = posterior;
    }
}
