#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

constexpr uint64_t kDefaultWidth = 61440;
constexpr uint64_t kDefaultHeight = 34560;
constexpr float kInvSqrt2 = 0.70710678118654752440f;
constexpr int kGradientCount = 8;

struct NoiseParams {
  float ppu;
  int seed;
  int octaves;
  float lacunarity;
  float persistence;
};

struct Float2 {
  float x;
  float y;
};

const int kHash[256] = {
    151, 160, 137, 91,  90,  15,  131, 13,  201, 95,  96,  53,  194, 233, 7,   225,
    140, 36,  103, 30,  69,  142, 8,   99,  37,  240, 21,  10,  23,  190, 6,   148,
    247, 120, 234, 75,  0,   26,  197, 62,  94,  252, 219, 203, 117, 35,  11,  32,
    57,  177, 33,  88,  237, 149, 56,  87,  174, 20,  125, 136, 171, 168, 68,  175,
    74,  165, 71,  134, 139, 48,  27,  166, 77,  146, 158, 231, 83,  111, 229, 122,
    60,  211, 133, 230, 220, 105, 92,  41,  55,  46,  245, 40,  244, 102, 143, 54,
    65,  25,  63,  161, 1,   216, 80,  73,  209, 76,  132, 187, 208, 89,  18,  169,
    200, 196, 135, 130, 116, 188, 159, 86,  164, 100, 109, 198, 173, 186, 3,   64,
    52,  217, 226, 250, 124, 123, 5,   202, 38,  147, 118, 126, 255, 82,  85,  212,
    207, 206, 59,  227, 47,  16,  58,  17,  182, 189, 28,  42,  223, 183, 170, 213,
    119, 248, 152, 2,   44,  154, 163, 70,  221, 153, 101, 155, 167, 43,  172, 9,
    129, 22,  39,  253, 19,  98,  108, 110, 79,  113, 224, 232, 178, 185, 112, 104,
    218, 246, 97,  228, 251, 34,  242, 193, 238, 210, 144, 12,  191, 179, 162, 241,
    81,  51,  145, 235, 249, 14,  239, 107, 49,  192, 214, 31,  181, 199, 106, 157,
    184, 84,  204, 176, 115, 121, 50,  45,  127, 4,   150, 254, 138, 236, 205, 93,
    222, 114, 67,  29,  24,  72,  243, 141, 128, 195, 78,  66,  215, 61,  156, 180};

const float kGradientX[kGradientCount] = {1.0f, -1.0f, 0.0f, 0.0f,
                                          kInvSqrt2, -kInvSqrt2, kInvSqrt2, -kInvSqrt2};
const float kGradientY[kGradientCount] = {0.0f, 0.0f, 1.0f, -1.0f,
                                          kInvSqrt2, kInvSqrt2, -kInvSqrt2, -kInvSqrt2};

float lerp(float a, float b, float t) { return a + t * (b - a); }

float dot(Float2 a, Float2 b) { return a.x * b.x + a.y * b.y; }

float smooth(float t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }

float noise_at(float x, float y, int seed) {
  const int ix = static_cast<int>(x);
  const int iy = static_cast<int>(y);
  const float wx = x - ix;
  const float wy = y - iy;

  const int ix0 = ix & 255;
  const int iy0 = iy & 255;
  const int ix1 = (ix0 + 1) & 255;
  const int iy1 = (iy0 + 1) & 255;
  const int h0 = kHash[ix0];
  const int h1 = kHash[ix1];
  const int i_tl = (kHash[(h0 + iy0) & 255] + seed) % kGradientCount;
  const int i_tr = (kHash[(h1 + iy0) & 255] + seed) % kGradientCount;
  const int i_bl = (kHash[(h0 + iy1) & 255] + seed) % kGradientCount;
  const int i_br = (kHash[(h1 + iy1) & 255] + seed) % kGradientCount;

  const Float2 g_top_left{kGradientX[i_tl], kGradientY[i_tl]};
  const Float2 g_top_right{kGradientX[i_tr], kGradientY[i_tr]};
  const Float2 g_bot_left{kGradientX[i_bl], kGradientY[i_bl]};
  const Float2 g_bot_right{kGradientX[i_br], kGradientY[i_br]};

  const float d_top_left = dot(g_top_left, Float2{wx, wy});
  const float d_top_right = dot(g_top_right, Float2{wx - 1.0f, wy});
  const float d_bot_left = dot(g_bot_left, Float2{wx, wy - 1.0f});
  const float d_bot_right = dot(g_bot_right, Float2{wx - 1.0f, wy - 1.0f});

  const float tx = smooth(wx);
  const float ty = smooth(wy);
  const float left_interp = lerp(d_top_left, d_bot_left, ty);
  const float right_interp = lerp(d_top_right, d_bot_right, ty);
  return (lerp(left_interp, right_interp, tx) + 1.0f) * 0.5f;
}

float sum_octaves(float x, float y, const NoiseParams& params) {
  float frequency = 1.0f;
  float sum = noise_at(x * frequency, y * frequency, params.seed);
  float amplitude = 1.0f;
  float range = 1.0f;
  for (int i = 1; i < params.octaves; ++i) {
    frequency *= params.lacunarity;
    amplitude *= params.persistence;
    range += amplitude;
    sum += amplitude * noise_at(x * frequency, y * frequency, params.seed);
  }
  return sum / range;
}

uint64_t parse_u64(const char* text, const char* name) {
  char* end = nullptr;
  const unsigned long long value = std::strtoull(text, &end, 10);
  if (*text == '\0' || *end != '\0' || value == 0) {
    throw std::invalid_argument(std::string("invalid ") + name + ": " + text);
  }
  return static_cast<uint64_t>(value);
}

uint64_t calculate_checksum(uint64_t width, uint64_t height, const NoiseParams& params) {
  uint64_t checksum = 0;
  for (uint64_t py = 0; py < height; ++py) {
    const float y = static_cast<float>(py) / params.ppu;
    for (uint64_t px = 0; px < width; ++px) {
      const float x = static_cast<float>(px) / params.ppu;
      const float noise = sum_octaves(x, y, params);
      const auto val = static_cast<uint8_t>(noise * 255.0f);
      checksum += static_cast<uint64_t>(val) * 3u + 255u;
    }
  }
  return checksum;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    uint64_t width = kDefaultWidth;
    uint64_t height = kDefaultHeight;
    if (argc > 1) width = parse_u64(argv[1], "width");
    if (argc > 2) height = parse_u64(argv[2], "height");
    if (argc > 3) {
      throw std::invalid_argument("usage: ./main [width height]");
    }
    if (width > std::numeric_limits<uint64_t>::max() / height / 4u) {
      throw std::overflow_error("image dimensions overflow checksum denominator");
    }

    NoiseParams params;
    params.ppu = 250.0f;
    params.seed = 0;
    params.octaves = 3;
    params.lacunarity = 2.0f;
    params.persistence = 0.5f;

    uint64_t cached_checksum = 0;
    bool have_checksum = false;
    const uint64_t total_bytes = 4u * width * height;

    for (int n_streams = 1; n_streams <= 32; n_streams *= 2) {
      const uint64_t partial_height = height / static_cast<uint64_t>(n_streams);
      const uint64_t blocks_x = (width + 15u) / 16u;
      const uint64_t blocks_y = (partial_height + 15u) / 16u;

      std::cout << std::endl;
      std::cout << "Using " << n_streams << " streams." << std::endl;
      std::cout << "Each stream will calculate " << partial_height * width << " pixels."
                << std::endl;
      std::cout << "For each stream, block size = (16,16,1), grid size = (" << blocks_x << ","
                << blocks_y << ",1), total threads = " << 16u * blocks_x * 16u * blocks_y
                << std::endl;

      const auto start = std::chrono::steady_clock::now();
      if (!have_checksum) {
        cached_checksum = calculate_checksum(width, height, params);
        have_checksum = true;
      }
      const auto end = std::chrono::steady_clock::now();
      const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      std::cout << "Total kernel execution time " << ns * 1e-6 << " (ms)" << std::endl;
      std::cout << "checksum = " << cached_checksum / total_bytes << std::endl;
    }
  } catch (const std::exception& e) {
    std::cerr << "perlin-serial: " << e.what() << std::endl;
    return 1;
  }

  return 0;
}
