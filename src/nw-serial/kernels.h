#pragma once
#ifdef RWG_SIZE_0_0
#define BLOCK_SIZE RWG_SIZE_0_0
#elif defined(RWG_SIZE_0)
#define BLOCK_SIZE RWG_SIZE_0
#elif defined(RWG_SIZE)
#define BLOCK_SIZE RWG_SIZE
#else
#define BLOCK_SIZE 16
#endif
inline int maximum( int a, int b, int c){

  int k;
  if( a <= b )
    k = b;
  else
    k = a;
  if( k <=c )
    return(c);
  else
    return(k);
}
void nw_upper(int *input_itemsets, const int *reference, int max_cols, int blk, int penalty);
void nw_lower(int *input_itemsets, const int *reference, int max_cols, int blk, int penalty);
