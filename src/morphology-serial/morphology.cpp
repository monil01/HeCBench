#include "morphology.h"

enum class MorphOpType {
    ERODE,
    DILATE,
};


template <MorphOpType opType>
inline unsigned char elementOp(unsigned char lhs, unsigned char rhs);

template <>
inline unsigned char elementOp<MorphOpType::ERODE>(unsigned char lhs, unsigned char rhs)
{
    return lhs < rhs ? lhs : rhs;
}

template <>
inline unsigned char elementOp<MorphOpType::DILATE>(unsigned char lhs, unsigned char rhs)
{
    return lhs > rhs ? lhs : rhs;
}

template <MorphOpType opType>
inline unsigned char borderValue();

template <>
inline unsigned char borderValue<MorphOpType::ERODE>()
{
    return BLACK;
}

template <>
inline unsigned char borderValue<MorphOpType::DILATE>()
{
    return WHITE;
}

// NOTE: step-efficient parallel scan
template <MorphOpType opType>
void twoWayScan(unsigned char* __restrict buffer,
                unsigned char* __restrict opArray,
                const int selSize)
{
  for (int tid = 0; tid < selSize; ++tid) {
    opArray[tid] = buffer[tid];
    opArray[tid + selSize] = buffer[tid + selSize];
  }

  unsigned char fwd_val[64], rev_val[64];
  const int ub = selSize - 1;

  for (int offset = 1; offset < selSize; offset *= 2) {
    const int lb = ub - offset; 
    // Original barriers: all lanes read this round before any lane writes.
    for (int tid = 0; tid < selSize; ++tid) {
      if (tid >= offset) fwd_val[tid] = elementOp<opType>(opArray[tid + ub], opArray[tid + lb]);
      if (tid <= lb) rev_val[tid] = elementOp<opType>(opArray[tid], opArray[tid + offset]);
    }
    for (int tid = 0; tid < selSize; ++tid) {
      if (tid >= offset) opArray[tid + ub] = fwd_val[tid];
      if (tid <= lb) opArray[tid] = rev_val[tid];
    }
  }
}


template <MorphOpType opType>
double morphology(unsigned char* img_d,
                unsigned char* tmp_d,
                const int width,
                const int height,
                const int hsize,
                const int vsize)
{
  int blockSize_x_h = hsize;
  int blockSize_y_h = 1;
  int gridSize_x_h = roundUp(width, blockSize_x_h);
  int gridSize_y_h = roundUp(height, blockSize_y_h);

  int blockSize_x_v = 1;
  int blockSize_y_v = vsize;
  int gridSize_x_v = roundUp(width, blockSize_x_v);
  int gridSize_y_v = roundUp(height, blockSize_y_v);

  // initialize the intermediate buffer may be required
  unsigned int memSize = width * height * sizeof(unsigned char);
  memset(tmp_d, 0, memSize);
  
  auto start = std::chrono::steady_clock::now();
  
  for (int by = 0; by < gridSize_y_h; ++by) {
    for (int bx = 0; bx < gridSize_x_h; ++bx) {
      unsigned char sMem[256];
      unsigned char* buffer = sMem;
      unsigned char* opArray = buffer + 2 * hsize;

      for (int tx = 0; tx < blockSize_x_h; ++tx) {
        const int tidx = tx + bx * blockSize_x_h;
        const int tidy = by * blockSize_y_h;
        buffer[tx] = tidx < width ? img_d[tidy * width + tidx] : 0;
        buffer[tx + hsize] = tidx + hsize < width ? img_d[tidy * width + tidx + hsize] : 0;
      }
      // Complete all shared loads, then all scan rounds, before output lanes.
      twoWayScan<opType>(buffer, opArray, hsize);

      for (int tx = 0; tx < blockSize_x_h; ++tx) {
        const int tidx = tx + bx * blockSize_x_h;
        const int tidy = by * blockSize_y_h;
        if (tidx < width && tidy < height) {
          if (tidx + hsize/2 < width - hsize/2) {
            tmp_d[tidy * width + tidx + hsize/2] = 
               elementOp<opType>(opArray[tx], opArray[tx + hsize - 1]);
          }
        }
      }
    }
  }

  for (int by = 0; by < gridSize_y_v; ++by) {
    for (int bx = 0; bx < gridSize_x_v; ++bx) {
      unsigned char sMem[256];
      unsigned char* buffer = sMem;
      unsigned char* opArray = buffer + 2 * vsize;

      for (int ty = 0; ty < blockSize_y_v; ++ty) {
        const int tidx = bx * blockSize_x_v;
        const int tidy = ty + by * blockSize_y_v;
        buffer[ty] = tidy < height ? tmp_d[tidy * width + tidx] : 0;
        buffer[ty + vsize] = tidy + vsize < height ? tmp_d[(tidy + vsize) * width + tidx] : 0;
      }
      twoWayScan<opType>(buffer, opArray, vsize);

      for (int ty = 0; ty < blockSize_y_v; ++ty) {
        const int tidx = bx * blockSize_x_v;
        const int tidy = ty + by * blockSize_y_v;
        if (tidx < width && tidy < height) {
          if (tidy + vsize/2 < height - vsize/2) {
            img_d[(tidy + vsize/2) * width + tidx] = 
                elementOp<opType>(opArray[ty], opArray[ty + vsize - 1]);
          }

          if (tidy < vsize/2 || tidy >= height - vsize/2) {
            img_d[tidy * width + tidx] = borderValue<opType>();
          }
        }
      }
    }
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  return time;
}

extern "C"
double erode(unsigned char* img_d,
             unsigned char* tmp_d,
             const int width,
             const int height,
             const int hsize,
             const int vsize)
{
  return morphology<MorphOpType::ERODE>(img_d, tmp_d, width, height, hsize, vsize);
}

extern "C"
double dilate(unsigned char* img_d,
              unsigned char* tmp_d,
              const int width,
              const int height,
              const int hsize,
              const int vsize)
{
  return morphology<MorphOpType::DILATE>(img_d, tmp_d, width, height, hsize, vsize);
}
