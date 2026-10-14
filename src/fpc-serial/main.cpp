#include <stdio.h>
#include <stdlib.h> 
#include <chrono>
#include <climits>
#include <cstdint>
#include <cerrno>
#include <cstring>
#include <string>

// Original OMP host ABI: LP64 words, 32-bit two's-complement int. Masked
// 16-bit fields remain POSITIVE ints, not sign-extended short values.
static_assert(CHAR_BIT == 8 && sizeof(unsigned) == 4 && sizeof(int) == 4 &&
              sizeof(unsigned long) == 8 && INT_MIN == -INT_MAX-1,
              "FPC requires the audited original LP64 host ABI");

unsigned char source_byte(unsigned draw) {
  // Define the original x86 OMP host's 32-bit variable-shift convention.
  // Original 0xFF << (rand()%256) was undefined C++; do not shift a ulong.
  return static_cast<unsigned char>(uint32_t{0xff} << ((draw % 256) & 31));
}

typedef unsigned long ulong;

ulong * convertBuffer2Array (char *cbuffer, unsigned size, unsigned step)
{
  unsigned i,j; 
  ulong * values = NULL;
  if (step != 4 || size == 0 || size % step != 0 ||
      posix_memalign((void**)&values, 1024, sizeof(ulong)*(size/step)) != 0)
    return NULL;
  for (i = 0; i < size / step; i++) {
    values[i] = 0;    // Initialize all elements to zero.
  }
  for (i = 0; i < size; i += step ){
    for (j = 0; j < step; j++){
      values[i / step] += (ulong)((unsigned char)cbuffer[i + j]) << (8*j);
    }
  }
  return values;
}

unsigned my_abs ( int x )
{
  const unsigned bits = static_cast<unsigned>(x);
  return (bits & 0x80000000u) ? 0u - bits : bits;
}

unsigned FPCCompress(ulong *values, unsigned size )
{
  unsigned compressable = 0;
  unsigned i;
  for (i = 0; i < size; i++) {
    // 000
    if(values[i] == 0){
      compressable += 1;
      continue;
    }
    // 001 010
    if(my_abs((int)(values[i])) <= 0xFF){
      compressable += 1;
      continue;
    }
    // 011
    if(my_abs((int)(values[i])) <= 0xFFFF){
      compressable += 2;
      continue;
    }
    //100  
    if(((values[i]) & 0xFFFF) == 0 ){
      compressable += 2;
      continue;
    }
    //101
    if( my_abs((int)((values[i]) & 0xFFFF)) <= 0xFF
        && my_abs((int)((values[i] >> 16) & 0xFFFF)) <= 0xFF){
      compressable += 2;
      continue;
    }
    //110
    unsigned byte0 = (values[i]) & 0xFF;
    unsigned byte1 = (values[i] >> 8) & 0xFF;
    unsigned byte2 = (values[i] >> 16) & 0xFF;
    unsigned byte3 = (values[i] >> 24) & 0xFF;
    if(byte0 == byte1 && byte0 == byte2 && byte0 == byte3){
      compressable += 1;
      continue;
    }
    //111
    compressable += 4;
  }
  return compressable;
}

unsigned f1(ulong value, bool* mask) {
  if (value == 0) {
    *mask = 1;
  } 
  return 1;
}

unsigned f2(ulong value, bool* mask) {
  if (my_abs((int)(value)) <= 0xFF) *mask = 1;
  return 1;
}

unsigned f3(ulong value, bool* mask) {
  if (my_abs((int)(value)) <= 0xFFFF) *mask = 1;
  return 2;
}

unsigned f4(ulong value, bool* mask) {
  if (((value) & 0xFFFF) == 0 ) *mask = 1;
  return 2;
}

unsigned f5(ulong value, bool* mask) {
  if ((my_abs((int)((value) & 0xFFFF))) <= 0xFF && 
      my_abs((int)((value >> 16) & 0xFFFF)) <= 0xFF) 
    *mask = 1;
  return 2;
}

unsigned f6(ulong value, bool* mask) {
  unsigned byte0 = (value) & 0xFF;
  unsigned byte1 = (value >> 8) & 0xFF;
  unsigned byte2 = (value >> 16) & 0xFF;
  unsigned byte3 = (value >> 24) & 0xFF;
  if (byte0 == byte1 && byte0 == byte2 && byte0 == byte3) 
    *mask = 1;
  return 1;
}

unsigned f7(ulong /*value*/, bool* mask) {
  *mask = 1;
  return 4;
}

void fpc (const ulong* values, unsigned *cmp_size, const int values_size, const int wgs)
{
  *cmp_size= 0;
  for (int team = 0; team < values_size / wgs; ++team) {
      // Lane zero's initialization precedes all lane atomics (first barrier).
      unsigned compressable = 0;
      const int WGS = wgs;
      for (int lid = 0; lid < WGS; ++lid) {
        int gid = team*WGS+lid;

        ulong value = values[gid];
        unsigned inc;

        // 000
        if (value == 0){
          inc = 1;
        }
        // 001 010
        else if ((my_abs((int)(value)) <= 0xFF)) {
          inc = 1;
        }
        // 011
        else if ((my_abs((int)(value)) <= 0xFFFF)) {
          inc = 2;
        }
        //100  
        else if ((((value) & 0xFFFF) == 0 )) {
          inc = 2;
        }
        //101
        else if ((my_abs((int)((value) & 0xFFFF))) <= 0xFF
            && my_abs((int)((value >> 16) & 0xFFFF)) <= 0xFF ) {
          inc = 2;
        }
        //110
        else if( (((value) & 0xFF) == ((value >> 8) & 0xFF)) &&
            (((value) & 0xFF) == ((value >> 16) & 0xFF)) &&
            (((value) & 0xFF) == ((value >> 24) & 0xFF)) ) {
          inc = 1;
        } else { 
          inc = 4;
        }

        // Fixed ascending-lane scalar order of the original unsigned atomics.
        compressable += inc;
      }
      // Second barrier: the last lane publishes the complete shared subtotal.
      cmp_size[0] += compressable;
  }
}

void fpc2 (const ulong* values, unsigned *cmp_size, const int values_size, const int wgs)
{
  *cmp_size= 0;
  for (int team = 0; team < values_size / wgs; ++team) {
      unsigned compressable = 0;
      const int WGS = wgs;
      for (int lid = 0; lid < WGS; ++lid) {
        int gid = team*WGS+lid;

        ulong value = values[gid];

        unsigned inc;

        bool m1 = 0;
        bool m2 = 0;
        bool m3 = 0;
        bool m4 = 0;
        bool m5 = 0;
        bool m6 = 0;
        bool m7 = 0;

        unsigned inc1 = f1(value, &m1);
        unsigned inc2 = f2(value, &m2);
        unsigned inc3 = f3(value, &m3);
        unsigned inc4 = f4(value, &m4);
        unsigned inc5 = f5(value, &m5);
        unsigned inc6 = f6(value, &m6);
        unsigned inc7 = f7(value, &m7);

        if (m1)
          inc = inc1;
        else if (m2)
          inc = inc2;
        else if (m3)
          inc = inc3;
        else if (m4)
          inc = inc4;
        else if (m5)
          inc = inc5;
        else if (m6)
          inc = inc6;
        else
          inc = inc7;

        compressable += inc;
      }
      cmp_size[0] += compressable;
  }
}

static bool positive_int(const char* arg, int& value) {
  char* end = nullptr;
  errno = 0;
  long parsed = strtol(arg, &end, 10);
  if (errno || end == arg || *end || parsed <= 0 || parsed > INT_MAX) return false;
  value = static_cast<int>(parsed);
  return true;
}

static bool save(const char* dir, const char* name, const void* data, size_t bytes) {
  if (!dir) return true;
  std::string path = std::string(dir) + "/" + name;
  FILE* fp = fopen(path.c_str(), "wb");
  if (!fp) return false;
  bool ok = fwrite(data, 1, bytes, fp) == bytes;
  return fclose(fp) == 0 && ok;
}

int main(int argc, char** argv) {
  if (argc != 3) {
    printf("Usage: %s <work-group size> <repeat>\n", argv[0]);
    return 1;
  }
  int wgs, repeat;
  if (!positive_int(argv[1], wgs) || !positive_int(argv[2], repeat) ||
      wgs % 2 != 0 || static_cast<unsigned>(wgs) >
          UINT_MAX / static_cast<unsigned>(wgs) / static_cast<unsigned>(wgs)) {
    fprintf(stderr, "Expected positive even work-group size with uint32 cube and positive int repeats\n");
    return 1;
  }

  // create the char buffer
  const int step = 4;
  const size_t size = (size_t)wgs * wgs * wgs;
  char* cbuffer = (char*) malloc (size * step);
  if (!cbuffer) { perror("malloc"); return 2; }

  srand(2);
  for (size_t i = 0; i < size*step; i++) {
    const unsigned char byte = source_byte(static_cast<unsigned>(rand()));
    memcpy(cbuffer + i, &byte, 1);
  }

  ulong *values = convertBuffer2Array (cbuffer, size, step);
  if (!values) { free(cbuffer); perror("packing allocation"); return 2; }
  unsigned values_size = size / step;
  const char* evidence = getenv("FPC_EVIDENCE_DIR");
  if (!save(evidence, "input.bin", cbuffer, size*step) ||
      !save(evidence, "values.bin", values, sizeof(ulong)*values_size)) {
    fprintf(stderr, "Cannot save requested input evidence\n");
    free(values); free(cbuffer); return 2;
  }

  // run on the host
  unsigned cmp_size = FPCCompress(values, values_size);

  // run on the device
  unsigned cmp_size_hw; 

  bool ok = true;
  unsigned completed1 = 0, completed2 = 0;

  // warmup
  fpc(values, &cmp_size_hw, values_size, wgs);
  ok = cmp_size_hw == cmp_size;
  const unsigned warmup1 = cmp_size_hw;

  auto start = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < repeat; i++) {
    fpc(values, &cmp_size_hw, values_size, wgs);
    ++completed1;
    if (cmp_size_hw != cmp_size) {
      printf("fpc failed %u != %u\n", cmp_size_hw, cmp_size);
      ok = false;
      break;
    }
  }

  auto end = std::chrono::high_resolution_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("fpc: average device offload time %f (s)\n", (time * 1e-9f) / repeat);

  // warmup
  fpc2(values, &cmp_size_hw, values_size, wgs);
  ok = ok && cmp_size_hw == cmp_size;
  const unsigned warmup2 = cmp_size_hw;

  start = std::chrono::high_resolution_clock::now();

  for (int i = 0; i < repeat; i++) {
    fpc2(values, &cmp_size_hw, values_size, wgs);
    ++completed2;
    if (cmp_size_hw != cmp_size) {
      printf("fpc2 failed %u != %u\n", cmp_size_hw, cmp_size);
      ok = false;
      break;
    }
  }

  end = std::chrono::high_resolution_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("fpc2: average device offload time %f (s)\n", (time * 1e-9f) / repeat);

  char report[1024];
  const int length = snprintf(report, sizeof(report),
      "{\"wgs\":%d,\"repeat\":%d,\"rng_draws\":%zu,\"packed_bytes\":%zu,"
      "\"values\":%u,\"teams\":%u,\"source_bytes\":%u,\"warmup_fpc\":%u,"
      "\"warmup_fpc2\":%u,\"fpc_repeats\":%u,\"fpc2_repeats\":%u,\"pass\":%s}\n",
      wgs, repeat, size*step, size, values_size, values_size/wgs, cmp_size,
      warmup1, warmup2, completed1, completed2, ok ? "true" : "false");
  if (length < 0 || static_cast<size_t>(length) >= sizeof(report) ||
      !save(evidence, "counts.json", report, static_cast<size_t>(length))) ok = false;
  printf("compressed bytes: %u; words: %u; timed repetitions: %u/%u\n",
         cmp_size, values_size, completed1, completed2);
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(values);
  free(cbuffer);
  return ok ? 0 : 3;
}
