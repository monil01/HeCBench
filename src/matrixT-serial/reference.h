#ifndef MATRIXT_SERIAL_REFERENCE_H
#define MATRIXT_SERIAL_REFERENCE_H
#include <cstddef>

// Independent inverse coordinate map: find source of each destination.
// Coarse swaps tile coordinates only; fine swaps local coordinates only.
inline size_t source_index(int kind, size_t destination, int size) {
    const size_t row = destination / size, col = destination % size;
    if (kind <= 1) return destination;
    if (kind == 2) return (col / 16 * 16 + row % 16) * size + row / 16 * 16 + col % 16;
    if (kind == 3) return (row / 16 * 16 + col % 16) * size + col / 16 * 16 + row % 16;
    return col * size + row;
}
#endif
