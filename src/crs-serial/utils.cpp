#include "utils.h"
#include <cstdint>
#include <stdexcept>

size_t align_value(size_t valueToAlign, size_t alignMask){
  if (alignMask == 0) throw std::invalid_argument("Zero CRS alignment");
  if (valueToAlign % alignMask != 0) {
    if (valueToAlign > SIZE_MAX - (alignMask - valueToAlign % alignMask))
      throw std::overflow_error("CRS alignment overflow");
    valueToAlign = valueToAlign + (alignMask - valueToAlign % alignMask);
  }

  return valueToAlign;
}

void generateRandomValue(char *data, size_t size){
  srand(123);
  for (size_t idx = 0; idx < size; ++idx) 
    *(data+idx) = rand() % 256;
}
