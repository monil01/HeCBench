// Serial translation of si-cuda (GPL-3.0; see ../si-cuda/LICENSE).
#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

inline size_t product(size_t a, size_t b) {
    if (b && a > std::numeric_limits<size_t>::max() / b)
        throw std::runtime_error("Size overflow");
    return a * b;
}

inline unsigned int unsignedOption(const std::string& s) {
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Invalid unsigned integer: " + s);
    size_t pos = 0;
    unsigned long long n = std::stoull(s, &pos);
    if (pos != s.size() || n > std::numeric_limits<unsigned int>::max())
        throw std::runtime_error("Unsigned integer out of range: " + s);
    return static_cast<unsigned int>(n);
}

inline std::string optionValue(int& i, int argc, char** argv, std::string& name) {
    size_t eq = name.find('=');
    if (eq != std::string::npos) {
        std::string value = name.substr(eq + 1);
        name.resize(eq);
        return value;
    }
    if (++i == argc) throw std::runtime_error("Missing value for " + name);
    return argv[i];
}

struct Dataset {
    unsigned int cardinality = 0, universe = 0;
    unsigned long totalElements = 0;
    std::vector<unsigned int> sizes, elements;
    std::vector<size_t> offsets;
};

inline Dataset readDataset(const std::string& path) {
    static_assert(sizeof(unsigned int) == 4 && sizeof(unsigned long) == 8,
                  "Original dataset format requires LP64");
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open input dataset: " + path);
    std::streamoff length = file.tellg();
    file.seekg(0);
    Dataset d;
    file.read(reinterpret_cast<char*>(&d.cardinality), sizeof(d.cardinality));
    file.read(reinterpret_cast<char*>(&d.universe), sizeof(d.universe));
    file.read(reinterpret_cast<char*>(&d.totalElements), sizeof(d.totalElements));
    if (!file) throw std::runtime_error("Truncated dataset header");
    size_t bytes = product(d.cardinality, sizeof(unsigned int));
    size_t elementBytes = product(d.totalElements, sizeof(unsigned int));
    if (length < 16 || bytes > static_cast<size_t>(length - 16) ||
        elementBytes != static_cast<size_t>(length - 16) - bytes)
        throw std::runtime_error("Dataset length does not match header");
    d.sizes.resize(d.cardinality);
    d.elements.resize(d.totalElements);
    file.read(reinterpret_cast<char*>(d.sizes.data()), bytes);
    file.read(reinterpret_cast<char*>(d.elements.data()), elementBytes);
    if (!file) throw std::runtime_error("Truncated dataset body");
    size_t offset = 0;
    for (unsigned int size : d.sizes) {
        d.offsets.push_back(offset);
        if (size > d.totalElements - offset)
            throw std::runtime_error("Set sizes exceed totalElements");
        offset += size;
    }
    if (offset != d.totalElements) throw std::runtime_error("Set sizes do not sum to totalElements");
    for (unsigned int element : d.elements)
        if (element > d.universe) throw std::runtime_error("Element exceeds universe");
    return d;
}

inline void writeDataset(const std::vector<std::vector<unsigned int>>& sets,
                         unsigned int universe, const std::string& path) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open output dataset: " + path);
    unsigned int cardinality = sets.size();
    unsigned long total = 0;
    for (const auto& set : sets) total += set.size();
    file.write(reinterpret_cast<const char*>(&cardinality), sizeof(cardinality));
    file.write(reinterpret_cast<const char*>(&universe), sizeof(universe));
    file.write(reinterpret_cast<const char*>(&total), sizeof(total));
    for (const auto& set : sets) {
        unsigned int size = set.size();
        file.write(reinterpret_cast<const char*>(&size), sizeof(size));
    }
    for (const auto& set : sets)
        file.write(reinterpret_cast<const char*>(set.data()), product(set.size(), sizeof(unsigned int)));
    file.close();
    if (!file) throw std::runtime_error("Failed writing dataset: " + path);
}
