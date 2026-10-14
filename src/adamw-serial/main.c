// Compatibility entry for callers retaining the former filename.
// The complete implementation and both build targets use main.cpp.
#ifndef __cplusplus
#error "AdamW now requires C++; use the provided Makefile or CMake target"
#endif
#include "main.cpp"
