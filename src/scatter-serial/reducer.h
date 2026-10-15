#pragma once
#include <limits>
// Scalar projection of the original Reducer, under the accompanying LICENSE.
enum ReductionType { SUM, MUL, DIV, MIN, MAX };
template <typename scalar_t, ReductionType REDUCE> struct Reducer {
  static inline scalar_t init() {
    if (REDUCE == MUL || REDUCE == DIV) return (scalar_t)1;
    else if (REDUCE == MIN) return std::numeric_limits<scalar_t>::max();
    else if (REDUCE == MAX) return std::numeric_limits<scalar_t>::lowest();
    else return (scalar_t)0;
  }
  static inline void update(scalar_t &val, scalar_t new_val) {
    if (REDUCE == SUM) val += new_val;
    else if (REDUCE == MUL) val *= new_val;
    else if (REDUCE == DIV) val /= new_val;
    else if ((REDUCE == MIN && new_val < val) ||
             (REDUCE == MAX && new_val > val)) val = new_val;
  }
  static inline void atomic_write(scalar_t *address, scalar_t val) {
    // No concurrent actors: one successful source atomic operation.
    update(*address, val);
  }
};
