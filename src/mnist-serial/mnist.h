#pragma once
// Source-compatible IDX loader; normalization remains double byte/255.0.
// Original loader provenance: https://github.com/projectgalateia/mnist
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <limits>

struct mnist_data { double data[28][28]; unsigned int label; };

static bool read_idx_int(FILE* file, unsigned int& value)
{
  unsigned char bytes[4];
  if (std::fread(bytes,1,4,file) != 4) return false;
  value = uint32_t(bytes[0])<<24 | uint32_t(bytes[1])<<16 |
          uint32_t(bytes[2])<<8 | bytes[3];
  return true;
}

static int mnist_load(const char* images, const char* labels,
                      mnist_data** result, unsigned int* count)
{
  *result = nullptr; *count = 0;
  FILE* image_file = std::fopen(images,"rb");
  FILE* label_file = std::fopen(labels,"rb");
  int status = 0;
  unsigned int magic, image_count, label_count, rows, columns;
  mnist_data* data = nullptr;
  if (!image_file || !label_file) {
    std::fprintf(stderr,"Error: input images or labels not found.\n");
    status = -1;
  } else if (!read_idx_int(image_file,magic) || magic != 2051) {
    std::fprintf(stderr,"Error: invalid input images.\n"); status = -2;
  } else if (!read_idx_int(label_file,magic) || magic != 2049) {
    std::fprintf(stderr,"Error: invalid input labels.\n"); status = -3;
  } else if (!read_idx_int(image_file,image_count) || !read_idx_int(label_file,label_count) ||
             image_count != label_count || image_count == 0) {
    std::fprintf(stderr,"Error: element counts of input files mismatch or are empty.\n"); status = -4;
  } else if (!read_idx_int(image_file,rows) || !read_idx_int(image_file,columns) ||
             rows != 28 || columns != 28) {
    std::fprintf(stderr,"Error: invalid input images.\n"); status = -2;
  } else if (image_count > std::numeric_limits<size_t>::max()/sizeof(mnist_data) ||
             !(data = static_cast<mnist_data*>(std::malloc(size_t(image_count)*sizeof(mnist_data))))) {
    std::fprintf(stderr,"Error: input allocation failed.\n"); status = -7;
  } else {
    for (unsigned int i = 0; i < image_count; ++i) {
      unsigned char pixels[784], label;
      if (std::fread(pixels,1,784,image_file) != 784 || std::fread(&label,1,1,label_file) != 1) {
        std::fprintf(stderr,"Error: truncated input images or labels.\n"); status = -5; break;
      }
      if (label > 9) { std::fprintf(stderr,"Error: invalid input label.\n"); status = -6; break; }
      for (int j = 0; j < 784; ++j) data[i].data[j/28][j%28] = pixels[j]/255.0;
      data[i].label = label;
    }
  }
  if (image_file) std::fclose(image_file);
  if (label_file) std::fclose(label_file);
  if (status) std::free(data);
  else { *result = data; *count = image_count; }
  return status;
}
