#define main benchmark_main
#include "main.cpp"
#undef main
#include <vector>

// Independent 64-bit modular multiplication, not production Schrage division.
static float modulo_rng(int seed)
{
  int64_t state = seed;
  int table[16];
  for (int k = 16; k >= 0; --k) {
    state = (state * 16807) % 2147483647;
    if (state < 0) state += 2147483647;
    if (k < 16) table[k] = (int)state;
  }
  return (1.0f / (float)2147483647) * table[table[0] / 134217728];
}

static uchar4 expected_pixel(uchar4 p)
{
  const int seed = -((int(p.x)+int(p.y)+int(p.z)+int(p.w))/4);
  float deviation = (modulo_rng(seed) - 0.55f) * 25.0f;
  uchar4 out;
  const unsigned char channels[4] = {p.x,p.y,p.z,p.w};
  unsigned char *dest[4] = {&out.x,&out.y,&out.z,&out.w};
  for (int c = 0; c < 4; ++c) {
    float value = float(channels[c]) + deviation;
    *dest[c] = value <= 0 ? 0 : value >= 255 ? 255 : (unsigned char)value;
  }
  return out;
}

int main(int argc, char **argv)
{
  if (argc != 2 || !bitmapPreflight(argv[1])) return 1;
  for (int seed = 0; seed >= -255; --seed) {
    int scratch[NTAB];
    if (ran1(seed,scratch) != modulo_rng(seed)) return 1;
  }
  SDKBitMap image; image.load(argv[1]);
  const int n = image.getWidth()*image.getHeight();
  std::vector<uchar4> actual(n), expected(n);
  const uchar4 *input = image.getPixels();
  for (int i = 0; i < n; ++i) expected[i] = expected_pixel(input[i]);
  for (int repetition = 0; repetition < 3; ++repetition) {
    transform(input, actual.data(), n);
    if (memcmp(actual.data(),expected.data(),n*sizeof(uchar4))) return 1;
  }
  // Unaligned logical tails, saturation extremes and every possible sum/4 seed.
  std::vector<uchar4> fixtures(1021), result(fixtures.size());
  for (int sum = 0; sum <= 1020; ++sum) {
    int left = sum;
    fixtures[sum].x = std::min(left,255); left -= fixtures[sum].x;
    fixtures[sum].y = std::min(left,255); left -= fixtures[sum].y;
    fixtures[sum].z = std::min(left,255); left -= fixtures[sum].z;
    fixtures[sum].w = left;
  }
  for (int count : {1,15,16,17,255,256,257,1021}) {
    transform(fixtures.data(),result.data(),count);
    for (int i = 0; i < count; ++i) {
      uchar4 expected = expected_pixel(fixtures[i]);
      if (memcmp(&expected,&result[i],sizeof(expected))) return 1;
    }
  }
  printf("PASS: 256 independent modular RNG seeds; every %d authentic image pixels/4 channels/3 repeats; all1021 seed sums and tails\n",n);
  return 0;
}
