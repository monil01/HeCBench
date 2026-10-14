#ifndef AES_BITMAP_GUARD_H
#define AES_BITMAP_GUARD_H

#include <cstdint>

static unsigned int bitmap16(const unsigned char *p) {
  return unsigned(p[0]) | (unsigned(p[1]) << 8);
}
static unsigned int bitmap32(const unsigned char *p) {
  return bitmap16(p) | (bitmap16(p + 2) << 16);
}

// The source SDK loader expects a 40-byte DIB, a complete palette for 8-bit
// images, positive dimensions and unpadded rows. AES needs complete 4x4 blocks.
// Validate these assumptions before that loader allocates or reads pixels.
static bool bitmapPreflight(const char *path) {
  FILE *file = fopen(path, "rb");
  if (!file) {
    fprintf(stderr, "Failed to load file %s\n", path);
    return false;
  }
  unsigned char header[54];
  bool valid = fread(header, 1, sizeof(header), file) == sizeof(header);
  long length = -1;
  if (fseek(file, 0, SEEK_END) == 0) length = ftell(file);
  fclose(file);
  if (valid) {
    const unsigned int width = bitmap32(header + 18);
    const unsigned int height = bitmap32(header + 22);
    const unsigned int bits = bitmap16(header + 28);
    const unsigned int offset = bits == 8 ? 1078 : 54;
    const uint64_t bytes = uint64_t(width) * height * (bits / 8);
    valid = header[0] == 'B' && header[1] == 'M' &&
            bitmap32(header + 14) == 40 && bitmap16(header + 26) == 1 &&
            (bits == 8 || bits == 24) && bitmap32(header + 30) == 0 &&
            width > 0 && height > 0 && width <= 16384 && height <= 16384 &&
            width % 4 == 0 && height % 4 == 0 &&
            bitmap32(header + 10) == offset &&
            bitmap32(header + 2) == bytes + offset &&
            length >= 0 && uint64_t(length) >= bytes + offset;
  }
  if (!valid) fprintf(stderr, "This is not a valid bitmap file.\n");
  return valid;
}
#endif
