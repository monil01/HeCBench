#ifndef PAD_SERIAL_PADDING_H
#define PAD_SERIAL_PADDING_H

#include <cstddef>
#include <vector>

#ifndef DOUBLE_PRECISION
#define DOUBLE_PRECISION 1
#endif
#if DOUBLE_PRECISION
using T = double;
#else
using T = float;
#endif
#ifndef REGISTERS
#define REGISTERS 32
#endif
static_assert(REGISTERS > 0, "REGISTERS must be positive");

// Each source task snapshots a tile before writing it. Execute tasks from
// the high end down, making the source's flags/barriers unnecessary.
inline void padding(T *matrix, std::size_t rows, std::size_t columns,
                    std::size_t extra, std::vector<T> &registers) {
    const std::size_t width = columns + extra;
    const std::size_t size = rows * width;
    const std::size_t tile = registers.size();
    const std::size_t tasks = (size - 1) / tile + 1;
    for (std::size_t task = 0; task < tasks; ++task) {
        const std::size_t high = (tasks - task) * tile;
        for (std::size_t j = 0; j < tile; ++j) {
            const std::size_t pos = high - 1 - j;
            const std::size_t x = pos % width;
            registers[j] = pos < size && x < columns
                               ? matrix[(pos / width) * columns + x] : T(0);
        }
        for (std::size_t j = 0; j < tile; ++j) {
            const std::size_t pos = high - 1 - j;
            if (pos < size) matrix[pos] = registers[j];
        }
    }
}
#endif
