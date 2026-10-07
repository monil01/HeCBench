#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "../ntt-cuda/modP.h"

static void intt_3_64k_modcrt(uint32 numTeams,
                              uint32 *__restrict dst,
                              const uint64 *__restrict src) {
  for (uint32 bidx = 0; bidx < numTeams; ++bidx) {
    uint64 buffer[512];

    for (uint32 tidx = 0; tidx < 64; ++tidx) {
      uint64 samples[8];
      uint32 fmem = (bidx << 9) | ((tidx & 0x3E) << 3) | (tidx & 0x1);
      uint32 tbuf = tidx << 3;

      for (int i = 0; i < 8; ++i) {
        samples[i] = src[fmem | (i << 1)];
      }
      ntt8(samples);

      for (int i = 0; i < 8; ++i) {
        buffer[tbuf | i] = _ls_modP(samples[i], ((tidx & 0x1) << 2) * i * 3);
      }
    }

    for (uint32 tidx = 0; tidx < 64; ++tidx) {
      uint64 samples[8];
      uint64 s8[8];
      uint32 fbuf = ((tidx & 0x38) << 3) | (tidx & 0x7);
      uint32 tmem = (bidx << 9) | ((tidx & 0x38) << 3) | (tidx & 0x7);

      for (int i = 0; i < 8; ++i) {
        samples[i] = buffer[fbuf | (i << 3)];
      }

      for (int i = 0; i < 4; ++i) {
        s8[2 * i] = _add_modP(samples[2 * i], samples[2 * i + 1]);
        s8[2 * i + 1] = _sub_modP(samples[2 * i], samples[2 * i + 1]);
      }

      for (int i = 0; i < 8; ++i) {
        uint32 out_idx = (((tmem | (i << 3)) & 0xf) << 12) |
                         ((tmem | (i << 3)) >> 4);
        dst[out_idx] = (uint32)_mul_modP(s8[i], 18446462594437939201UL, valP);
      }
    }
  }
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    std::printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = std::atoi(argv[1]);
  if (repeat <= 0) {
    std::printf("repeat must be positive\n");
    return 1;
  }

  const int nttLen = 64 * 1024;
  uint64 *ntt = (uint64 *)std::malloc((size_t)nttLen * sizeof(uint64));
  uint32 *res = (uint32 *)std::malloc((size_t)nttLen * sizeof(uint32));
  if (ntt == NULL || res == NULL) {
    std::printf("allocation failed\n");
    std::free(ntt);
    std::free(res);
    return 1;
  }

  std::srand(123);
  for (int i = 0; i < nttLen; ++i) {
    uint64 hi = (uint64)std::rand();
    uint64 lo = (uint64)std::rand();
    ntt[i] = (hi << 32) | lo;
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    intt_3_64k_modcrt((uint32)(nttLen / 512), res, ntt);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (us)\n",
              (time * 1e-3f) / repeat);

  uint64 checksum = 0;
  for (int i = 0; i < nttLen; ++i) {
    checksum += res[i];
  }
  std::printf("Checksum: %lu\n", checksum);

  std::free(ntt);
  std::free(res);
  return 0;
}
