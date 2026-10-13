#ifndef FILEREADER_H
#define FILEREADER_H
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>
class FileReader {
  std::vector<char> data;
public:
  explicit FileReader(char *name, void * = nullptr) {
    std::ifstream file(name, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open input file");
    data.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    data.push_back('\0');
  }
  char *getPtr() { return data.data(); }
  void *getFileEnd() { return data.data() + data.size() - 1; }
};
#endif
