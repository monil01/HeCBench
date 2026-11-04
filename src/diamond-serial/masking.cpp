/****
  DIAMOND protein aligner
  Copyright (C) 2013-2017 Benjamin Buchfink <buchfink@gmail.com>

  This program is free software: you can redistribute it and/or modify
  it under the terms of the GNU Affero General Public License as
  published by the Free Software Foundation, either version 3 of the
  License, or (at your option) any later version.

  This program is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU Affero General Public License for more details.

  You should have received a copy of the GNU Affero General Public License
  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 ****/

#include "app/basic/masking.h"
#include <chrono>
#include <climits>


#define SEQ_LEN 33
inline double firstRepeatOffsetProb(const double probMult, const int maxRepeatOffset) {
  if (probMult < 1 || probMult > 1)
    return (1 - probMult) / (1 - pow(probMult, (double)maxRepeatOffset));
  else
    return 1.0 / maxRepeatOffset;
}

void maskProbableLetters(const int size,
    unsigned char *seqBeg,
    const float *probabilities,
    const unsigned char *maskTable) {

  const double minMaskProb = 0.5;
  for (int i=0; i<size; i++)
    if (probabilities[i] >= minMaskProb)
      seqBeg[i] = maskTable[seqBeg[i]];
}

int calcRepeatProbs(float *letterProbs,
    const unsigned char *seqBeg,
    const int size,
    const int maxRepeatOffset,
    const double *likelihoodRatioMatrix, // 64 by 64 matrix,
    const double b2b,
    const double f2f0,
    const double f2b,
    const double b2fLast_inv,
    const double *pow_lkp,
    double *foregroundProbs,
    const int scaleStepSize,
    double *scaleFactors)
{

  double backgroundProb = 1.0;
  for (int k=0; k < size ; k++) {

    const int v0 = seqBeg[k];
    const int k_cap = k < maxRepeatOffset ? k : maxRepeatOffset;

    const int pad1 = k_cap - 1;
    const int pad2 = maxRepeatOffset - k_cap; // maxRepeatOffset - k, then 0                   when k > maxRepeatOffset
    const int pad3 = k - k_cap;               // 0                  , then maxRepeatOffset - k when k > maxRepeatOffset

    double accu = 0;

    for (int i = 0; i < k_cap; i++) {

      const int idx1 = pad1 - i;
      const int idx2 = pad2 + i;
      const int idx3 = pad3 + i;

      const int v1 = seqBeg[idx3];
      accu += foregroundProbs[idx1];
      foregroundProbs[idx1] = ( (f2f0 * foregroundProbs[idx1]) +
          (backgroundProb * pow_lkp[idx2]) ) *
        likelihoodRatioMatrix[v0*64+v1];
    }

    backgroundProb = (backgroundProb * b2b) + (accu * f2b);

    if (k % scaleStepSize == scaleStepSize - 1) {
      const double scale = 1 / backgroundProb;
      scaleFactors[k / scaleStepSize] = scale;

      for (int i=0; i< k_cap; i++)
        foregroundProbs[i] = foregroundProbs[i] * scale;

      backgroundProb = 1;
    }

    letterProbs[k] = (float)(backgroundProb);
  }

  double accu = 0;
  for (int i=0 ; i < maxRepeatOffset; i++) {
    accu += foregroundProbs[i];
    foregroundProbs[i] = f2b;
  }

  const double fTot = backgroundProb * b2b + accu * f2b;
  backgroundProb = b2b;

  const double fTot_inv = 1/ fTot ;
  for (int k=(size-1) ; k >= 0 ; k--){


    float nonRepeatProb = letterProbs[k] * backgroundProb * fTot_inv;
    letterProbs[k] = 1.f - nonRepeatProb;

    //const int k_cap  = std::min(k, maxRepeatOffset);
    const int k_cap = k < maxRepeatOffset ? k : maxRepeatOffset;

    if (k % scaleStepSize == scaleStepSize - 1) {
      const double scale = scaleFactors[k/ scaleStepSize];

      for (int i=0; i< k_cap; i++)
        foregroundProbs[i] = foregroundProbs[i] * scale;

      backgroundProb *= scale;
    }

    const double c0 = f2b * backgroundProb;
    const int v0= seqBeg[k];

    double accu = 0;
    for (int i = 0; i < k_cap; i++) {


      const int v1 =  seqBeg[k-(i+1)];
      const double f = foregroundProbs[i] * likelihoodRatioMatrix[v0*64+v1];

      accu += pow_lkp[k_cap-(i+1)]*f;
      foregroundProbs[i] = c0 + f2f0 * f;
    }

    // At k=0 there are no offset states (accu=0); do not read powers[50].
    const double p = k == 0 ? 0. : k > maxRepeatOffset ? 1. : pow_lkp[maxRepeatOffset - k]*b2fLast_inv;
    backgroundProb = (b2b * backgroundProb) + accu*p;
  }

  const double bTot = backgroundProb;
  return (fabs(fTot - bTot) > fmax(fTot, bTot) / 1e6);
}

auto_ptr<Masking> Masking::instance;
const uint8_t Masking::bit_mask = 128;

Masking::Masking(const Score_matrix &score_matrix)
{
  const double lambda = score_matrix.lambda(); // 0.324032
  for (unsigned r=0; r<size; ++r)
    std::fill(likelihoodRatioMatrix_[r], likelihoodRatioMatrix_[r]+size, 0.0);
  for (unsigned i = 0; i < size; ++i) {
    mask_table_x_[i] = value_traits.mask_char;
    mask_table_bit_[i] = (uint8_t)i | bit_mask;
    for (unsigned j = 0; j < size; ++j)
      if (i < value_traits.alphabet_size && j < value_traits.alphabet_size)
        likelihoodRatioMatrix_[i][j] = exp(lambda * score_matrix(i, j));
  }
  std::copy(likelihoodRatioMatrix_, likelihoodRatioMatrix_ + size, probMatrixPointers_);
  int firstGapCost = score_matrix.gap_extend() + score_matrix.gap_open();
  firstGapProb_ = exp(-lambda * firstGapCost);
  otherGapProb_ = exp(-lambda * score_matrix.gap_extend());
  firstGapProb_ /= (1 - otherGapProb_);
}

void Masking::operator()(Letter *seq, size_t len) const
{

  tantan::maskSequences((tantan::uchar*)seq, (tantan::uchar*)(seq + len), 50,
      (tantan::const_double_ptr*)probMatrixPointers_,
      0.005, 0.05,
      0.9,
      0, 0,
      0.5, (const tantan::uchar*)mask_table_x_);
}

unsigned char* Masking::call_opt(Sequence_set &seqs) const
{
  const size_t n = seqs.get_length();
  size_t total = 0;
  for (size_t i=0; i<n; ++i) total += seqs.length(i);
  printf("There are %zu sequences and the total sequence length is %zu\n", n, total);
  unsigned char *result = static_cast<unsigned char*>(malloc(std::max(size_t(1), total)));
  if (!result) throw std::bad_alloc();
  size_t offset = 0;
  for (size_t i=0; i<n; ++i) {
    memcpy(result+offset, seqs.ptr(i), seqs.length(i));
    offset += seqs.length(i);
  }
  printf("Timing the mask sequences on serial CPU...\n");
  const auto start = std::chrono::steady_clock::now();
  const int maxRepeatOffset = 50, scaleStepSize = 16;
  const double b2b = 0.995, f2f0 = 0.95, f2b = 0.05;
  const double growth = 1.0 / 0.9;
  const double last = 0.005 * firstRepeatOffsetProb(growth, maxRepeatOffset);
  double powers[50], p = last;
  for (int j=0; j<50; ++j) { powers[j]=p; p*=growth; }
  offset = 0;
  for (size_t i=0; i<n; ++i) {
    const size_t length = seqs.length(i);
    if (length > INT_MAX) { free(result); throw std::length_error("Sequence too long"); }
    std::vector<float> probabilities(length);
    std::vector<double> scales(length/scaleStepSize+1);
    double foreground[50] = {};
    calcRepeatProbs(probabilities.data(), result+offset, int(length),
                    maxRepeatOffset, &likelihoodRatioMatrix_[0][0],
                    b2b, f2f0, f2b, 1.0/last, powers, foreground,
                    scaleStepSize, scales.data());
    maskProbableLetters(int(length), result+offset, probabilities.data(),
                        reinterpret_cast<const unsigned char*>(mask_table_x_));
    offset += length;
  }
  message_stream << "Total time (maskSequences) on serial CPU = "
    << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
    << " s" << std::endl;
  return result;
}

void Masking::call_opt(Letter *seq, size_t len) const
{
  // CPU
  tantale::maskSequences((tantan::uchar*)seq, (tantan::uchar*)(seq + len), 50,
      (tantan::const_double_ptr*)probMatrixPointers_,
      0.005, 0.05,
      0.9,
      0, 0,
      0.5, (const tantan::uchar*)mask_table_x_);
}



void Masking::mask_bit(Letter *seq, size_t len) const
{

  tantan::maskSequences((tantan::uchar*)seq, (tantan::uchar*)(seq + len), 50,
      (tantan::const_double_ptr*)probMatrixPointers_,
      0.005, 0.05,
      0.9,
      0, 0,
      0.5,		(const tantan::uchar*)mask_table_bit_);
}

void Masking::bit_to_hard_mask(Letter *seq, size_t len, size_t &n) const
{
  for (size_t i = 0; i < len; ++i)
    if (seq[i] & bit_mask) {
      seq[i] = value_traits.mask_char;
      ++n;
    }
}

void Masking::remove_bit_mask(Letter *seq, size_t len) const
{
  for (size_t i = 0; i < len; ++i)
    if (seq[i] & bit_mask)
      seq[i] &= ~bit_mask;
}

void mask_worker(Atomic<size_t> *next, Sequence_set *seqs, const Masking *masking, bool hard_mask)
{
  size_t i;
  //int cnt = 0;

  while ((i = (*next)++) < seqs->get_length())
  {
    if (hard_mask)
      //masking->operator()(seqs->ptr(i), seqs->length(i));
      masking->call_opt(seqs->ptr(i), seqs->length(i));
    else
      masking->mask_bit(seqs->ptr(i), seqs->length(i));
    //cnt++;
    //if (cnt == 2) break;
  }
}

void mask_seqs(Sequence_set &seqs, const Masking &masking, bool hard_mask)
{
  if (!hard_mask) {
    for (size_t i=0; i<seqs.get_length(); ++i)
      masking.mask_bit(seqs.ptr(i), seqs.length(i));
    return;
  }
  // Compute from the unmodified input, before the independent tantan reference.
  std::unique_ptr<unsigned char, decltype(&free)> actual(masking.call_opt(seqs), &free);
  printf("Timing the mask sequences on CPU...\n");
  const auto start = std::chrono::steady_clock::now();
  for (size_t i=0; i<seqs.get_length(); ++i)
    masking(seqs.ptr(i), seqs.length(i));
  message_stream << "Total time (maskSequences) on the CPU = "
    << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
    << " s" << std::endl;
  printf("Verify the sequences...\n");
  size_t offset = 0, errors = 0;
  for (size_t i=0; i<seqs.get_length(); ++i) {
    if (memcmp(actual.get()+offset, seqs.ptr(i), seqs.length(i)) != 0) {
      printf("error at i=%zu  length=%zu\n", i, seqs.length(i));
      ++errors;
    }
    // Continue the search with the computed serial kernel output.
    memcpy(seqs.ptr(i), actual.get()+offset, seqs.length(i));
    offset += seqs.length(i);
  }
  if (errors) throw std::runtime_error("Masking verification failed");
  printf("Success\n");
}
