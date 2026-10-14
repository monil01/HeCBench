// Scalar equivalent of all original OMP/CUDA packet-lane dot products.
#include "utils.h"
#include <stdexcept>

static void coding(int k, int index, const long *in, long *out,
                   const unsigned int *bm, int size, int m, int w)
{
  if (m < MIN_M || m > MAX_M || w < MIN_W || w > MAX_W ||
      k < 1 || k > MAX_K || index < 0 || size < 0 || size % w != 0 ||
      !in || !out || !bm)
    throw std::invalid_argument("Invalid CRS packet encoding arguments");
  // A group comprises w contiguous long packets from each source block.
  for (int group = 0; group < size; group += w) {
    for (int row = 0; row < m * w; ++row) {
      long result = 0;
      for (int source = 0; source < k * w; ++source) {
        if (bm[index + source] & (1u << row))
          result ^= in[(source / w) * size + group + source % w];
      }
      out[(row / w) * size + group + row % w] = result;
    }
  }
}

void m_1_w_4_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 1, 4);
}

void m_1_w_5_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 1, 5);
}

void m_1_w_6_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 1, 6);
}

void m_1_w_7_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 1, 7);
}

void m_1_w_8_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 1, 8);
}

void m_2_w_4_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 2, 4);
}

void m_2_w_5_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 2, 5);
}

void m_2_w_6_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 2, 6);
}

void m_2_w_7_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 2, 7);
}

void m_2_w_8_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 2, 8);
}

void m_3_w_4_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 3, 4);
}

void m_3_w_5_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 3, 5);
}

void m_3_w_6_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 3, 6);
}

void m_3_w_7_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 3, 7);
}

void m_3_w_8_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 3, 8);
}

void m_4_w_4_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 4, 4);
}

void m_4_w_5_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 4, 5);
}

void m_4_w_6_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 4, 6);
}

void m_4_w_7_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 4, 7);
}

void m_4_w_8_coding(int k, int index, const long *in, long *out,
                      const unsigned int *bm, int, int, int size)
{
  coding(k, index, in, out, bm, size, 4, 8);
}

coding_func coding_func_array[] = {
  m_1_w_4_coding, m_1_w_5_coding, m_1_w_6_coding, m_1_w_7_coding, m_1_w_8_coding,
  m_2_w_4_coding, m_2_w_5_coding, m_2_w_6_coding, m_2_w_7_coding, m_2_w_8_coding,
  m_3_w_4_coding, m_3_w_5_coding, m_3_w_6_coding, m_3_w_7_coding, m_3_w_8_coding,
  m_4_w_4_coding, m_4_w_5_coding, m_4_w_6_coding, m_4_w_7_coding, m_4_w_8_coding
};

