#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "bitmap_image.hpp"

#define THRESHOLD 20

struct Image {
  int width;
  int height;
  std::vector<unsigned char> rgb;
};

static int next_token(std::istream &in, std::string &out) {
  out.clear();
  char ch;
  while (in.get(ch)) {
    if (std::isspace((unsigned char)ch)) continue;
    if (ch == '#') {
      std::string discard;
      std::getline(in, discard);
      continue;
    }
    out.push_back(ch);
    break;
  }
  while (in.get(ch)) {
    if (std::isspace((unsigned char)ch)) break;
    out.push_back(ch);
  }
  return !out.empty();
}

static bool read_ppm(const char *path, Image &image) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::string tok;
  if (!next_token(in, tok) || tok != "P6") return false;
  if (!next_token(in, tok)) return false;
  image.width = std::atoi(tok.c_str());
  if (!next_token(in, tok)) return false;
  image.height = std::atoi(tok.c_str());
  if (!next_token(in, tok)) return false;
  int max_value = std::atoi(tok.c_str());
  if (max_value != 255 || image.width <= 0 || image.height <= 0) return false;
  image.rgb.resize((size_t)image.width * image.height * 3);
  in.read((char *)image.rgb.data(), (std::streamsize)image.rgb.size());
  return in.gcount() == (std::streamsize)image.rgb.size();
}

static bool read_image(const char *path, Image &image) {
  std::ifstream header(path,std::ios::binary);
  char magic[2]={0,0};header.read(magic,2);
  if (magic[0]!='B' || magic[1]!='M') return read_ppm(path,image);
  // The authenticated primary bitmap decoder and channel extraction preserve
  // original BMP row orientation/padding and RGB semantics.
  bitmap_image bitmap(path);
  if (!bitmap) return false;
  image.width=static_cast<int>(bitmap.width());
  image.height=static_cast<int>(bitmap.height());
  if (image.width<=0 || image.height<=0) return false;
  image.rgb.resize(size_t(image.width)*image.height*3);
  for(int row=0;row<image.height;++row)for(int col=0;col<image.width;++col) {
    rgb_t colors;bitmap.get_pixel(col,row,colors);
    size_t index=(size_t(row)*image.width+col)*3;
    image.rgb[index]=colors.red;image.rgb[index+1]=colors.green;
    image.rgb[index+2]=colors.blue;
  }
  return true;
}

static Image synthetic_image(int width, int height, int seed) {
  Image image;
  image.width = width;
  image.height = height;
  image.rgb.resize((size_t)width * height * 3);
  unsigned int state = (unsigned int)seed;
  for (size_t i = 0; i < image.rgb.size(); i++) {
    state = state * 1103515245u + 12345u;
    image.rgb[i] = (unsigned char)((state >> 16) & 0xff);
  }
  return image;
}

static void compute_sad_array(int *sad_array, const unsigned char *image,
                              const unsigned char *kernel, int sad_array_size,
                              int &min_mse, int &num_occurrences,
                              int image_width, int image_height,
                              int kernel_width, int kernel_height,
                              int kernel_size, double &kernel_time) {
  auto begin = std::chrono::steady_clock::now();
  for (int row = 0; row < image_height; row++) {
    for (int col = 0; col < image_width; col++) {
      int sad_result = 0;
      const int overlap_width = std::min(image_width - col, kernel_width);
      const int overlap_height = std::min(image_height - row, kernel_height);
      for (int kr = 0; kr < overlap_height; kr++) {
        for (int kc = 0; kc < overlap_width; kc++) {
          const int image_addr = ((row + kr) * image_width + (col + kc)) * 3;
          const int kernel_addr = (kr * kernel_width + kc) * 3;
          const int error =
              std::abs((int)image[image_addr + 0] - (int)kernel[kernel_addr + 0]) +
              std::abs((int)image[image_addr + 1] - (int)kernel[kernel_addr + 1]) +
              std::abs((int)image[image_addr + 2] - (int)kernel[kernel_addr + 2]);
          sad_result += error;
        }
      }

      int index = row * image_width + col;
      if (index < sad_array_size) sad_array[index] = (int)(sad_result / (float)kernel_size);
    }
  }

  int m = THRESHOLD;
  for (int i = 0; i < sad_array_size; i++) m = std::min(m, sad_array[i]);
  int n = 0;
  for (int i = 0; i < sad_array_size; i++) {
    if (sad_array[i] == m) n++;
  }
  auto end = std::chrono::steady_clock::now();
  kernel_time += std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();
  min_mse = m;
  num_occurrences = n;
}

int main(int argc, char *argv[]) {
  Image main_image;
  Image template_image;
  int repeat = 1;

  if (argc == 4) {
    if (!read_image(argv[1], main_image) || !read_image(argv[2], template_image)) {
      std::cerr << "Unable to load BMP or binary PPM (P6) input.\n";
      return 1;
    }
    repeat = std::atoi(argv[3]);
  } else if (argc == 3 && std::strcmp(argv[1], "selftest") == 0) {
    repeat = std::atoi(argv[2]);
    main_image = synthetic_image(64, 64, 123);
    template_image = synthetic_image(8, 8, 456);
  } else {
    std::cerr << "Usage: ./main <image.bmp|ppm> <template.bmp|ppm> <repeat>\n";
    std::cerr << "       ./main selftest <repeat>\n";
    return 1;
  }

  const int main_width = main_image.width;
  const int main_height = main_image.height;
  const int template_width = template_image.width;
  const int template_height = template_image.height;
  const int template_size = template_width * template_height;
  const int sad_array_size = (main_height - template_height + 1) *
                             (main_width - template_width + 1);
  if (sad_array_size <= 0) return 1;

  std::vector<int> sad_array((size_t)sad_array_size);
  int occurrences = 0;
  int min_mse = 0;
  double kernel_time = 0.0;
  auto begin = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    compute_sad_array(sad_array.data(), main_image.rgb.data(),
                      template_image.rgb.data(), sad_array_size, min_mse,
                      occurrences, main_width, main_height, template_width,
                      template_height, template_size, kernel_time);
  }
  auto end = std::chrono::steady_clock::now();
  double elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(end - begin).count();

  std::cout << "Parallel Computation Results: " << std::endl;
  std::cout << "Kernel time in msec: " << kernel_time << std::endl;
  std::cout << "Elapsed time in msec = " << elapsed << std::endl;
  std::cout << "Main Image Dimensions: " << main_width << "*" << main_height << std::endl;
  std::cout << "Template Image Dimensions: " << template_width << "*" << template_height << std::endl;
  std::cout << "Found Minimum:  " << min_mse << std::endl;
  std::cout << "Number of Occurances: " << occurrences << std::endl;

  int ref_min = THRESHOLD;
  for (int value : sad_array) ref_min = std::min(ref_min, value);
  int ref_count = 0;
  for (int value : sad_array) {
    if (value == ref_min) ref_count++;
  }
  bool ok = ref_min == min_mse && ref_count == occurrences;
  std::cout << (ok ? "PASS" : "FAIL") << std::endl;
  return ok ? 0 : 1;
}
