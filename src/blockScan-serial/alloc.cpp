#include "block.hpp"
// Preserve even original unused h_gpu allocation: caller cannot elide this
// opaque allocation call or fold it with the separately compiled caller delete.
BLOCK_OPAQUE int* new_host(size_t n){return new int[n];}
