#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define rot(x, k) (((x) << (k)) | ((x) >> (32 - (k))))

#define mix(a, b, c) \
{ \
  a -= c;  a ^= rot(c, 4);  c += b; \
  b -= a;  b ^= rot(a, 6);  a += c; \
  c -= b;  c ^= rot(b, 8);  b += a; \
  a -= c;  a ^= rot(c,16);  c += b; \
  b -= a;  b ^= rot(a,19);  a += c; \
  c -= b;  c ^= rot(b, 4);  b += a; \
}

#define final(a, b, c) \
{ \
  c ^= b; c -= rot(b,14); \
  a ^= c; a -= rot(c,11); \
  b ^= a; b -= rot(a,25); \
  c ^= b; c -= rot(b,16); \
  a ^= c; a -= rot(c,4);  \
  b ^= a; b -= rot(a,14); \
  c ^= b; c -= rot(b,24); \
}

static unsigned int mix_remainder(unsigned int a,
                                  unsigned int b,
                                  unsigned int c,
                                  unsigned int k0,
                                  unsigned int k1,
                                  unsigned int k2,
                                  unsigned int length)
{
  switch (length) {
    case 12: c += k2; b += k1; a += k0; break;
    case 11: c += k2 & 0xffffff; b += k1; a += k0; break;
    case 10: c += k2 & 0xffff; b += k1; a += k0; break;
    case 9:  c += k2 & 0xff; b += k1; a += k0; break;
    case 8:  b += k1; a += k0; break;
    case 7:  b += k1 & 0xffffff; a += k0; break;
    case 6:  b += k1 & 0xffff; a += k0; break;
    case 5:  b += k1 & 0xff; a += k0; break;
    case 4:  a += k0; break;
    case 3:  a += k0 & 0xffffff; break;
    case 2:  a += k0 & 0xffff; break;
    case 1:  a += k0 & 0xff; break;
    case 0:  return c;
  }

  final(a, b, c);
  return c;
}

static unsigned int hashlittle_words(const unsigned int* k,
                                     unsigned int length,
                                     unsigned int initval)
{
  unsigned int a, b, c;
  a = b = c = 0xdeadbeef + length + initval;

  while (length > 12) {
    a += k[0];
    b += k[1];
    c += k[2];
    mix(a, b, c);
    length -= 12;
    k += 3;
  }

  return mix_remainder(a, b, c, k[0], k[1], k[2], length);
}

static unsigned int hashlittle_bytes(const void* key, size_t length, unsigned int initval)
{
  unsigned int words[16] = {};
  std::memcpy(words, key, length);
  return hashlittle_words(words, static_cast<unsigned int>(length), initval);
}

static void jk3_hash_kernel_serial(const std::vector<unsigned int>& lengths,
                                   const std::vector<unsigned int>& initvals,
                                   const std::vector<unsigned int>& keys,
                                   std::vector<unsigned int>& out)
{
  for (size_t id = 0; id < out.size(); ++id) {
    unsigned int length = lengths[id];
    unsigned int initval = initvals[id];
    const unsigned int* k = &keys[id * 16];

    unsigned int a, b, c;
    a = b = c = 0xdeadbeef + length + initval;

    while (length > 12) {
      a += k[0];
      b += k[1];
      c += k[2];
      mix(a, b, c);
      length -= 12;
      k += 3;
    }

    out[id] = mix_remainder(a, b, c, k[0], k[1], k[2], length);
  }
}

int main(int argc, char** argv)
{
  if (argc != 4) {
    std::printf("Usage: %s <block size> <number of strings> <repeat>\n", argv[0]);
    return 1;
  }

  const int block_size = std::atoi(argv[1]);
  const unsigned long n_strings = std::strtoul(argv[2], nullptr, 10);
  const int repeat = std::atoi(argv[3]);
  if (block_size <= 0 || n_strings == 0 || repeat <= 0) {
    std::fprintf(stderr, "All arguments must be positive.\n");
    return 1;
  }

  const char* str = "Four score and seven years ago";
  unsigned int c = hashlittle_bytes(str, 30, 1);
  std::printf("input string: %s hash is %.8x\n", str, c);

  std::vector<unsigned int> keys(n_strings * 16);
  std::vector<unsigned int> lengths(n_strings);
  std::vector<unsigned int> initvals(n_strings);
  std::vector<unsigned int> out(n_strings);

  srand(2);
  unsigned char src[64] = {};
  std::memcpy(src, str, std::strlen(str));
  for (unsigned long i = 0; i < n_strings; ++i) {
    std::memcpy(&keys[i * 16], src, 64);
    lengths[i] = rand() % 61;
    initvals[i] = i % 2;
  }

  auto start = std::chrono::steady_clock::now();
  for (int n = 0; n < repeat; ++n) {
    jk3_hash_kernel_serial(lengths, initvals, keys, out);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time : %f (s)\n", (time * 1e-9f) / repeat);

  std::printf("Verify the results computed on the device..\n");
  bool error = false;
  for (unsigned long i = 0; i < n_strings; ++i) {
    c = hashlittle_words(&keys[i * 16], lengths[i], initvals[i]);
    if (out[i] != c) {
      std::printf("Error: at %lu gpu hash is %.8x  cpu hash is %.8x\n", i, out[i], c);
      error = true;
      break;
    }
  }

  std::printf("%s\n", error ? "FAIL" : "PASS");
  return error ? 2 : 0;
}
