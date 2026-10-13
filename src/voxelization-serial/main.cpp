// Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. MIT; see LICENSE.
#include "voxelization.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cout << "Usage: \n    ./main data/test/  100\n"
              << "    Run voxelization with data under ./data/test/ for 100 times\n";
    return 0;
  }
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(argv[2], &end, 10);
  if (errno || end == argv[2] || *end || parsed <= 0 || parsed > INT_MAX) {
    std::cerr << "ERROR: repeat must be a positive 32-bit integer\n";
    return 1;
  }
  const int repeat = static_cast<int>(parsed);
  std::string folder = argv[1];
  if (!folder.empty() && folder.back() != '/') folder += '/';
  DIR* directory = opendir(folder.c_str());
  if (!directory) { std::cout << "No such folder: " << argv[1] << '\n'; return 1; }
  std::vector<std::string> files;
  while (dirent* entry = readdir(directory)) {
    const std::string filename = entry->d_name;
    if (filename.size() >= 4 && filename.compare(filename.size()-4, 4, ".bin") == 0)
      files.push_back(filename);
  }
  closedir(directory);
  std::sort(files.begin(), files.end());
  std::cout << "Number of files: " << files.size() << std::endl;
  try {
    for (const auto& filename : files) {
      const std::string path = folder + filename;
      std::cout << "\n<<<<<<<<<<<\nload file: " << path << std::endl;
      const auto points = load_points(path.c_str());
      std::cout << "find points num: " << points.size() / features << std::endl;
      VoxelState state(points.size() / features);
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; ++i) voxelization_pass(points, state);
      double elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
      std::printf("Average execution time of the voxelization kernel: %f (us)\n", elapsed / repeat);
      std::cout << "valid_num: " << state.valid_num << std::endl;
      start = std::chrono::steady_clock::now();
      for (int i = 0; i < repeat; ++i) feature_extraction_pass(state);
      elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-start).count();
      std::printf("Average execution time of the feature extraction kernel: %f (us)\n", elapsed / repeat);
      std::cout << ">>>>>>>>>>>" << std::endl;
    }
  } catch (const std::exception& error) {
    std::cerr << "ERROR: " << error.what() << '\n';
    return 1;
  }
  return 0;
}
