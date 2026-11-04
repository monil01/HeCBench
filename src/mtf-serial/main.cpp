#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>

std::vector<char> mtf(const std::vector<char> &word) {
  std::vector<char> list(256);
  std::vector<char> d_list(256);
  std::vector<char> d_word(word);

  for (size_t counter = 0; counter < word.size(); counter++) {
    std::copy(list.begin(), list.end(), d_list.begin());
    auto w = d_word[counter];
    auto iter = std::find(d_list.begin(), d_list.end(), d_word[counter]);
    if (d_list[0] != w) {
      // An absent symbol needs one slot: drop the last fixed-capacity entry.
      const auto shift_end = iter == d_list.end() ? d_list.end() - 1 : iter;
      std::copy(d_list.begin(), shift_end, list.begin() + 1);
      list[0] = w;
    }
  }

  std::copy(list.begin(), list.end(), d_list.begin());
  for (size_t counter = 0; counter < list.size(); counter++) {
    auto iter = std::find(d_word.begin(), d_word.end(), d_list[counter]);
    while (iter != d_word.end()) {
      *iter = static_cast<char>(counter);
      iter = std::find(iter + 1, d_word.end(), d_list[counter]);
    }
  }
  return d_word;
}

int main(int argc, char *argv[]) {
  if (argc != 3) {
    printf("Usage: %s <string length> <repeat>\n", argv[0]);
    return 1;
  }

  const size_t len = atol(argv[1]);
  const int repeat = atoi(argv[2]);
  const char *a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

  std::vector<char> word(len);
  srand(123);
  for (size_t i = 0; i < len; i++) word[i] = a[rand() % 52];

  auto d_result = mtf(word);
  auto h_result = mtf(word);
  bool ok = d_result == h_result;
  if (ok) {
    printf("PASS\n");
  } else {
    if (len < 16) {
      printf("host: ");
      for (size_t i = 0; i < len; i++) printf("%d ", h_result[i]);
      printf("\ndevice: ");
      for (size_t i = 0; i < len; i++) printf("%d ", d_result[i]);
      printf("\n");
    }
    printf("FAIL\n");
    return 1;
  }

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) mtf(word);
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  std::cout << "Average execution time: " << (time * 1e-9f) / repeat
            << " (s)\n";
  return 0;
}
