// Lossless actual-data observer. NEVER called from timed production kernels.
#include "attention.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include <dirent.h>
#include <sys/stat.h>

static size_t used_bytes(const char *root) {
  DIR *dir = opendir(root);
  if (!dir) throw std::runtime_error("capture directory missing");
  size_t used = 0;
  while (dirent *entry = readdir(dir)) {
    struct stat st;
    std::string path = std::string(root)+"/"+entry->d_name;
    if (stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode)) used += st.st_size;
  }
  closedir(dir);
  return used;
}
static bool share(const std::string &path, const void *p, size_t bytes, const char *root) {
  FILE *f = std::fopen(path.c_str(), "r+b");
  size_t length = 0;
  if (f) {
    if (std::fseek(f, 0, SEEK_END) || std::ftell(f) < 0) { std::fclose(f); throw std::runtime_error("capture seek"); }
    length = (size_t)std::ftell(f);
    std::rewind(f);
    std::vector<unsigned char> chunk(65536);
    size_t common = length < bytes ? length : bytes;
    for (size_t off = 0; off < common;) {
      size_t n = common-off < chunk.size() ? common-off : chunk.size();
      if (std::fread(chunk.data(), 1, n, f) != n) { std::fclose(f); throw std::runtime_error("capture read"); }
      if (std::memcmp(chunk.data(), (const unsigned char*)p+off, n)) { std::fclose(f); return false; }
      off += n;
    }
  }
  if (bytes > length) {
    if (used_bytes(root) + bytes-length > 500000000ULL) {
      if (f) std::fclose(f);
      throw std::runtime_error("lossless capture exceeds500MB; preserve failure, never sample");
    }
    if (!f) f = std::fopen(path.c_str(), "w+b");
    if (!f) throw std::runtime_error("capture open");
    if (std::fseek(f, (long)length, SEEK_SET) ||
        std::fwrite((const unsigned char*)p+length, 1, bytes-length, f) != bytes-length) {
      std::fclose(f); throw std::runtime_error("capture write");
    }
  }
  if (f && std::fclose(f)) throw std::runtime_error("capture close");
  return true;
}
void observe(const char *root, uint64_t tokens, uint32_t heads, uint32_t dim,
             int dtype, const char *stage, const char *field, const void *p, size_t bytes) {
  if (!root) return;
  // Share only AFTER complete actual byte comparisons; never expected RNG data.
  std::string file;
  bool is_lse = std::strstr(field, "lse") != nullptr;
  if (is_lse) file = std::strcmp(stage, "input") == 0 ? "input-f32.bin" : "merged-lse.bin";
  else file = dtype == 0 ? "input-f32.bin" : dtype == 1 ? "input-f16.bin" : "input-bf16.bin";
  if (!share(std::string(root)+"/"+file, p, bytes, root)) {
    file = "actual-"+std::to_string(tokens)+"-"+std::to_string(heads)+"-"+std::to_string(dim)+"-"+
           std::to_string(dtype)+"-"+stage+"-"+field+".bin";
    if (!share(std::string(root)+"/"+file, p, bytes, root))
      throw std::runtime_error("capture fallback differs from existing actual view");
  }
  FILE *meta = std::fopen((std::string(root)+"/observations.tsv").c_str(), "a");
  if (!meta) throw std::runtime_error("capture descriptor open");
  bool ok = std::fprintf(meta, "%llu\t%u\t%u\t%d\t%s\t%s\t%s\t%zu\twhole-actual-byte-checked\n",
                         (unsigned long long)tokens, heads, dim, dtype, stage, field, file.c_str(), bytes) > 0;
  if (std::fclose(meta) || !ok) throw std::runtime_error("capture descriptor write");
}
