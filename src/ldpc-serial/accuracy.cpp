// Expected decoder results come exclusively from expanded-H/exclusion-min math,
// parity equations and known codewords, never from a production decode.
#define main benchmark_main
#include "main.cpp"
#undef main
#include "reference.h"
#include <limits>

static_assert(CW == 2 && MCW == 40 && Z == 96 && MAX_ITERATION == 10 &&
              MAX_SIM == 500 && MIN_CODEWORD == 2000 && MIN_FER == 2000000,
              "original standard configuration must not be reduced");

struct CompactFixture {
  char rows[BLK_ROW] = {}, columns[BLK_COL] = {};
  h_element check[H_COMPACT1_ROW * H_COMPACT1_COL] = {};
  h_element variable[H_COMPACT2_ROW * H_COMPACT2_COL] = {};
};

static CompactFixture compact_fixture() {
  CompactFixture fixture;
  for (int r = 0; r < BLK_ROW; ++r)
    for (int c = 0; c < BLK_COL; ++c)
      if (h_base[r][c] >= 0) {
        h_element value = {(char)r, (char)c, (char)h_base[r][c], 1};
        fixture.check[fixture.rows[r]++ * H_COMPACT1_ROW + r] = value;
        fixture.variable[fixture.columns[c]++ * H_COMPACT2_COL + c] = value;
      }
  return fixture;
}

static bool exact_float(float a, float b) {
  return std::isfinite(a) && std::isfinite(b) && memcmp(&a, &b, sizeof(float)) == 0;
}

static bool decode_compare(const ReferenceGraph &graph, const CompactFixture &fixture,
                            const std::vector<float> &channel,
                            std::vector<int> &decisions, unsigned long long &checked) {
  const int frames = CW * MCW, edges = graph.edge_check.size();
  std::vector<float> working = channel;
  std::vector<float> message(frames * ROW * BLK_COL, -37.f), delta(message.size(), -53.f);
  decisions.assign(frames * COL, -1);
  ReferenceState expected;
  expected.app = channel;
  expected.R.resize(frames * edges);
  expected.delta.resize(frames * edges);
  expected.decisions.resize(frames * COL, -1);
  for (int iteration = 0; iteration < MAX_ITERATION; ++iteration) {
    if (iteration == 0)
      ldpc_cnp_kernel_1st_iter(working.data(), delta.data(), message.data(), fixture.rows, fixture.check);
    else
      ldpc_cnp_kernel(working.data(), delta.data(), message.data(), fixture.rows, fixture.check);
    reference_check_phase(graph, expected, iteration == 0);
    for (int f = 0; f < frames; ++f)
      for (int edge = 0; edge < edges; ++edge) {
        int address = f * ROW * BLK_COL + (graph.edge_column[edge] / Z) * ROW + graph.edge_check[edge];
        if (!exact_float(message[address], expected.R[f * edges + edge]) ||
            !exact_float(delta[address], expected.delta[f * edges + edge])) {
          printf("FAIL check phase iteration=%d frame=%d edge=%d\n", iteration, f, edge); return false;
        }
        checked += 2;
      }
    bool last = iteration == MAX_ITERATION - 1;
    if (last)
      ldpc_vnp_kernel_last_iter(working.data(), delta.data(), decisions.data(), fixture.columns, fixture.variable);
    else
      ldpc_vnp_kernel_normal(working.data(), delta.data(), fixture.columns, fixture.variable);
    reference_variable_phase(graph, expected, last);
    for (int i = 0; i < frames * COL; ++i) {
      if (!exact_float(working[i], expected.app[i])) {
        printf("FAIL belief iteration=%d variable=%d\n", iteration, i); return false;
      }
      ++checked;
      if (last && decisions[i] != expected.decisions[i]) {
        printf("FAIL decision variable=%d\n", i); return false;
      }
    }
  }
  // Return ONLY the independent decoder's bits for expected statistics and
  // known-word assertions. Production bits above are comparison subjects.
  decisions = expected.decisions;
  return true;
}

static bool check_encoder_and_parity() {
  std::vector<int> information(INFO_LEN), code(COL);
  for (int pattern = 0; pattern < 6; ++pattern) {
    for (int i = 0; i < INFO_LEN; ++i) {
      if (pattern == 0) information[i] = 0;
      if (pattern == 1) information[i] = 1;
      if (pattern == 2) information[i] = i & 1;
      if (pattern == 3) information[i] = i == 0;
      if (pattern == 4) information[i] = i == INFO_LEN - 1;
      if (pattern == 5) information[i] = ((i * 37 + i / 13) % 17) < 8;
    }
    structure_encode(information.data(), code.data(), h_base);
    std::vector<int> expected = independently_encode(information.data());
    if (expected != code || independent_syndrome(code.data()) != 0) return false;
    code[(pattern * 397) % COL] ^= 1;
    if (independent_syndrome(code.data()) == 0) return false;
  }
  puts("PASS encoder against independent GF2 linear solve, expanded parity and corrupted-codeword rejection");
  return true;
}

static bool check_channel() {
  std::vector<int> bits(INFO_LEN), expected_bits(INFO_LEN), code(COL);
  info_gen(bits.data(), 91473);
  srand(91473);
  for (int &b : expected_bits) b = rand() % 2;
  if (bits != expected_bits) return false;
  for (int i = 0; i < COL; ++i) code[i] = i & 1;
  std::vector<float> transmitted(COL), received(COL), likelihood(COL);
  modulation(code.data(), transmitted.data());
  for (int i = 0; i < COL; ++i) if (transmitted[i] != (code[i] ? -1.f : 1.f)) return false;
  sigma = 0.5f;
  const float observations[] = {-4.f, -1.f, -0.125f, 0.f, 0.125f, 1.f, 4.f};
  for (int i = 0; i < COL; ++i) received[i] = observations[i % 7];
  llr_init(likelihood.data(), received.data());
  for (int i = 0; i < COL; ++i) {
    long double y = received[i];
    long double expected = ((y+1)*(y+1) - (y-1)*(y-1)) / (2.L * sigma * sigma);
    if (likelihood[i] != expected) return false;
  }
  // Source polar rejection draws are recreated from the RNG, expected Gaussian
  // transform uses long-double log/sqrt; no expected output from awgn/decode.
  awgn(transmitted.data(), received.data(), 81723);
  srand(81723);
  long double worst = 0, noise_sum = 0, noise_square = 0;
  for (int i = 0; i < COL; ++i) {
    float u, v, radius;
    do {
      u = (float(rand()) / float(RAND_MAX)) * 2.f - 1.f;
      v = (float(rand()) / float(RAND_MAX)) * 2.f - 1.f;
      radius = u*u + v*v;
    } while (radius >= 1);
    if (radius <= 0) return false;
    long double noise = static_cast<long double>(u) * std::sqrt(-2.L * std::log((long double)radius) / radius);
    long double expected = transmitted[i] + sigma * noise;
    long double error = std::fabs(static_cast<long double>(received[i]) - expected);
    if (!std::isfinite(received[i]) || error > 1e-3L * std::max(1.L, std::fabs(expected))) return false;
    if (error > worst) worst = error;
    long double residual = received[i] - transmitted[i];
    noise_sum += residual; noise_square += residual * residual;
  }
  if (std::fabs(noise_sum / COL) > 0.06L || std::fabs(noise_square / COL - 0.25L) > 0.06L) return false;
  printf("PASS info RNG/BPSK/analytic log-likelihood/independent polar AWGN: %d samples, max_error=%.9Lg\n", COL, worst);
  return true;
}

static bool check_error_semantics() {
  std::vector<int> information(CW * MCW * INFO_LEN), bits(CW * MCW * COL);
  error_result zero = error_check(information.data(), bits.data());
  if (zero.bit_error || zero.frame_error) return false;
  bits[(CW * MCW - 1) * COL + INFO_LEN - 1] = 1;
  error_result fault = error_check(information.data(), bits.data());
  if (fault.bit_error != 1 || fault.frame_error != 1) return false;
  bits[(CW * MCW - 1) * COL + INFO_LEN - 1] = 0;
  bits[COL - 1] = 1;
  fault = error_check(information.data(), bits.data());
  if (fault.bit_error || fault.frame_error) return false; // Original metric excludes parity bits.
  info_bin = information.data();
  std::vector<float> beliefs(COL, 0.f);
  if (parity_check(beliefs.data()) != 0) return false; // Original helper uses >=0 and info errors.
  beliefs[INFO_LEN-1] = -1;
  if (parity_check(beliefs.data()) != 1) return false;
  info_bin = nullptr;
  puts("PASS final-frame/info-bit faults, parity-bit metric exclusion and original parity_check info/tie semantics");
  return true;
}

static bool basic_decode_checks(const ReferenceGraph &graph, const CompactFixture &fixture,
                                unsigned long long &checked) {
  std::vector<float> channel(CW * MCW * COL);
  std::vector<int> decisions, information(INFO_LEN), code(COL);
  for (int frame = 0; frame < CW * MCW; ++frame) {
    for (int i = 0; i < INFO_LEN; ++i) information[i] = ((frame+3)*(i+11) % 31) < 14;
    structure_encode(information.data(), code.data(), h_base);
    if (independent_syndrome(code.data()) != 0) return false;
    for (int i = 0; i < COL; ++i) channel[frame*COL+i] = code[i] ? -12.f : 12.f;
  }
  if (!decode_compare(graph, fixture, channel, decisions, checked)) return false;
  for (int i = 0; i < CW * MCW * COL; ++i) if (decisions[i] != (channel[i] < 0)) return false;
  puts("PASS all80 noiseless nonuniform valid codewords, all184320 decisions and every iteration message/belief exact");
  std::fill(channel.begin(), channel.end(), 0.f);
  if (!decode_compare(graph, fixture, channel, decisions, checked)) return false;
  for (int bit : decisions) if (bit != 1) return false;
  puts("PASS zero-LLR tie rule: original final APP>0 else1 across all80 words");
  for (int i = 0; i < CW * MCW * COL; ++i)
    channel[i] = (i % 11 == 0) ? -1500.f : ((i % 13 == 0) ? 1500.f : (i % 29 - 14) * 0.125f);
  if (!decode_compare(graph, fixture, channel, decisions, checked)) return false;
  puts("PASS check-node signs/minimum ties/zero/sentinel1000 and nonuniform lane/frame coverage");
  // Simple mathematical exclusion-min examples, independent of two-min kernel.
  float incoming[] = {-4, -2, 3, 3, 0.5f};
  const float expected[] = {-0.375f, -0.375f, 0.375f, 0.375f, 1.5f};
  for (int i = 0; i < 5; ++i) if (exclusion_message(incoming, 5, i) != expected[i]) return false;
  return true;
}

static int full_channel_sets(const ReferenceGraph &graph, const CompactFixture &fixture,
                             unsigned long long &checked) {
  std::vector<int> information(INFO_LEN), code(COL), batch_info(CW * MCW * INFO_LEN), decisions;
  std::vector<float> transmitted(COL), received(COL), likelihood(COL), channel(CW * MCW * COL);
  int total_words = 0, total_bits = 0, total_frames = 0, batches = 0;
  srand(69012);
  float rate = 0.5f, snr = snr_array[0];
  sigma = 1.0f/sqrt(2.0f*rate*pow(10.0f,(snr/10.0f)));
  FILE *summary = fopen("source_summary.txt", "w");
  if (!summary) return 1;
  while (total_frames <= MIN_FER && total_words <= MIN_CODEWORD) {
    total_words += CW * MCW;
    for (int frame = 0; frame < CW * MCW; ++frame) {
      info_gen(information.data(), rand());
      structure_encode(information.data(), code.data(), h_base);
      if (independent_syndrome(code.data()) != 0) { fclose(summary); return 1; }
      modulation(code.data(), transmitted.data());
      awgn(transmitted.data(), received.data(), rand());
      llr_init(likelihood.data(), received.data());
      std::copy(information.begin(), information.end(), batch_info.begin() + frame * INFO_LEN);
      std::copy(likelihood.begin(), likelihood.end(), channel.begin() + frame * COL);
    }
    if (!decode_compare(graph, fixture, channel, decisions, checked)) { fclose(summary); return 1; }
    // These counters are source statistics for identical fresh-LLR repetitions,
    // not a shortened benchmark. Native main executes all500 decodes; expected
    // mathematical result is computed once per distinct channel input set.
    int bits = 0, frames = 0;
    for (int f = 0; f < CW * MCW; ++f) {
      int frame_bits = 0;
      for (int i = 0; i < INFO_LEN; ++i) frame_bits += batch_info[f*INFO_LEN+i] != decisions[f*COL+i];
      bits += frame_bits; frames += frame_bits != 0;
    }
    total_bits += bits * MAX_SIM;
    total_frames += frames * MAX_SIM;
    fprintf(summary, "# codewords = %d, CW=%d, MCW=%d\n", total_words, CW, MCW);
    fprintf(summary, "total bit error = %d\n", total_bits);
    fprintf(summary, "total frame error = %d\n", total_frames);
    fprintf(summary, "BER = %1.2e, FER = %1.2e\n", (float)total_bits/total_words/INFO_LEN, (float)total_frames/total_words);
    ++batches;
  }
  fclose(summary);
  printf("PASS full source CPU/expanded-H accuracy: %d batches, %d distinct codewords, all10 iterations/messages/beliefs/decisions exact; checked=%llu\n", batches, total_words, checked);
  return batches == 26 && total_words == 2080 ? 0 : 1;
}

int main(int argc, char **argv) {
  ReferenceGraph graph = expanded_graph();
  CompactFixture fixture = compact_fixture();
  if (graph.edge_check.size() != 7296) return 1;
  unsigned long long checked = 0;
  if (argc == 2 && strcmp(argv[1], "--full-source") == 0) return full_channel_sets(graph, fixture, checked);
  if (!check_encoder_and_parity() || !check_channel() || !check_error_semantics() ||
      !basic_decode_checks(graph, fixture, checked)) return 1;
  printf("PASS independent LDPC parity/encoder/channel/check-node/likelihood/known-word/failure suite; exact comparisons=%llu\n", checked);
  return 0;
}
