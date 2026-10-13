#pragma once
#include <vector>

std::vector<unsigned char> read_input(const char* filename, int size);
std::vector<int> construct_suffix_array(const std::vector<unsigned char>& input);
long source_checksum(const std::vector<int>& suffixes);
// O(n) permutation and lexicographic certificate, independent of construction.
bool valid_suffix_array(const std::vector<unsigned char>& input,
                        const std::vector<int>& suffixes);
