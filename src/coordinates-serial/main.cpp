#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "utils.hpp"

template <typename T>
void coordinates_transform(const int num_coords, const int repeat) {
  std::vector<lonlat_2d<T>> input(num_coords);
  std::vector<cartesian_2d<T>> output(num_coords);
  std::vector<cartesian_2d<T>> ref_output(num_coords);

  lonlat_2d<T> origin;
  origin.x = static_cast<T>(90);
  origin.y = static_cast<T>(45);

  for (int i = 0; i < num_coords; ++i) {
    input[i].x = static_cast<T>(std::rand() % 360 - 180);
    input[i].y = static_cast<T>(std::rand() % 180 - 90);
  }

  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; ++i) {
    std::transform(input.cbegin(), input.cend(), output.begin(),
                   to_cartesian_functor<T>(origin));
  }
  const auto end = std::chrono::steady_clock::now();
  const auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average execution time of device transform: %f (us)\n",
              (time * 1e-3) / repeat);

  for (int i = 0; i < 10; ++i) {
    std::transform(input.cbegin(), input.cend(), ref_output.begin(),
                   to_cartesian_functor<T>(origin));
  }

  bool ok = true;
  for (int i = 0; i < num_coords; ++i) {
    if (!(output[i] == ref_output[i])) {
      ok = false;
      break;
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::printf("Usage: %s <number of coordinates> <repeat>\n", argv[0]);
    return 1;
  }

  const int num_coords = std::atoi(argv[1]);
  const int repeat = std::atoi(argv[2]);
  if (num_coords < 0 || repeat <= 0) {
    std::printf("Usage: %s <number of coordinates> <repeat>\n", argv[0]);
    return 1;
  }

  std::srand(123);

  std::printf("\nDouble-precision coordinates transform\n");
  coordinates_transform<double>(num_coords, repeat);

  std::printf("\nSingle-precision coordinates transform\n");
  coordinates_transform<float>(num_coords, repeat);

  return 0;
}
