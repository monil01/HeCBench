#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

static void integer(std::ofstream& file, uint32_t value)
{
  for (int shift = 24; shift >= 0; shift -= 8) file.put(char(value >> shift));
}
static void split(const std::filesystem::path& directory, const std::string& prefix, int count)
{
  std::ofstream images(directory/(prefix+"-images.idx3-ubyte"),std::ios::binary);
  std::ofstream labels(directory/(prefix+"-labels.idx1-ubyte"),std::ios::binary);
  integer(images,2051); integer(images,count); integer(images,28); integer(images,28);
  integer(labels,2049); integer(labels,count);
  for (int image = 0; image < count; ++image) {
    for (int y = 0; y < 28; ++y)
      for (int x = 0; x < 28; ++x) images.put(char((image*17+y*7+x*11)%256));
    labels.put(char(image%10));
  }
  if (!images || !labels) throw std::runtime_error("Fixture write failed");
}
int main(int argc, char** argv)
{
  if (argc != 2 || std::filesystem::path(argv[1]).filename() != "smoke-fixture") return 1;
  const std::filesystem::path directory = argv[1];
  std::filesystem::create_directories(directory);
  split(directory,"train",4); split(directory,"t10k",2);
  std::ofstream bad(directory/"truncated-images.idx3-ubyte",std::ios::binary);
  std::ofstream labels(directory/"truncated-labels.idx1-ubyte",std::ios::binary);
  integer(bad,2051); integer(bad,1); integer(bad,28); integer(bad,28); bad.put(char(1));
  integer(labels,2049); integer(labels,1); labels.put(char(0));
  std::printf("Separate synthetic smoke fixture: 4 training / 2 test images, not original MNIST\n");
  return bad && labels ? 0 : 1;
}
