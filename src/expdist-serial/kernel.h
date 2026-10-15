#ifndef block_size_x
#define block_size_x 32
#endif
#ifndef block_size_y
#define block_size_y 8
#endif

#ifndef tile_size_x
#define tile_size_x 4
#endif
#ifndef tile_size_y
#define tile_size_y 4
#endif

#ifndef reduce_block_size
#define reduce_block_size 256
#endif

#include <cstdint>
template<typename T>void distance(const T*,const T*,int,int,const T*,const T*,T*);
template<typename T>T reduce_cross_term(const T*,int,int,int);
