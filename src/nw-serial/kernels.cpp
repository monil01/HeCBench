#include "kernels.h"
// Existing serial OMP/CUDA tile-lane/barrier translation, moved verbatim.
#define SCORE(i,j) input_itemsets_l[j + i * (BLOCK_SIZE+1)]
#define REF(i,j) reference_l[j + i * BLOCK_SIZE]
void nw_upper(int *input_itemsets, const int *reference, int max_cols, int blk, int penalty) {
  const int global_work=blk, offset_r=0, offset_c=0;
        for (int bx = 0; bx < (int)global_work; bx++) {
          int input_itemsets_l [(BLOCK_SIZE + 1) *(BLOCK_SIZE+1)];
          int reference_l [BLOCK_SIZE*BLOCK_SIZE];

          // Base elements
          int base = offset_r * max_cols + offset_c;
          int b_index_x = bx;
          int b_index_y = blk - 1 - bx;
          int block_base = base + max_cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x;

          // Init: iterate over all tx.
          for (int tx = 0; tx < BLOCK_SIZE; tx++) {
            int index    = block_base + tx + ( max_cols + 1 );
            int index_n  = block_base + tx + ( 1 );
            int index_w  = block_base + ( max_cols );
            int index_nw = block_base;

            if (tx == 0) SCORE(tx, 0) = input_itemsets[index_nw + tx];

            for ( int ty = 0 ; ty < BLOCK_SIZE ; ty++)  {
              REF(ty, tx) =  reference[index + max_cols * ty];
            }

            SCORE((tx + 1), 0) = input_itemsets[index_w + max_cols * tx];
            SCORE(0, (tx + 1)) = input_itemsets[index_n];
          }

          for( int m = 0 ; m < BLOCK_SIZE ; m++){
            for (int tx = 0; tx <= m; tx++) {
              int t_index_x =  tx + 1;
              int t_index_y =  m - tx + 1;
              SCORE(t_index_y, t_index_x) = maximum( SCORE((t_index_y-1), (t_index_x-1)) + REF((t_index_y-1), (t_index_x-1)),
                    SCORE((t_index_y),   (t_index_x-1)) - (penalty),
                    SCORE((t_index_y-1), (t_index_x))   - (penalty));
            }
          }

          for( int m = BLOCK_SIZE - 2 ; m >=0 ; m--){
            for (int tx = 0; tx <= m; tx++) {
              int t_index_x =  tx + BLOCK_SIZE - m ;
              int t_index_y =  BLOCK_SIZE - tx;
              SCORE(t_index_y, t_index_x) = maximum(  SCORE((t_index_y-1), (t_index_x-1)) + REF((t_index_y-1), (t_index_x-1)),
                    SCORE((t_index_y),   (t_index_x-1)) - (penalty),
                    SCORE((t_index_y-1), (t_index_x))   - (penalty));
            }
          }

          for (int tx = 0; tx < BLOCK_SIZE; tx++) {
            int index = block_base + tx + ( max_cols + 1 );
            for ( int ty = 0 ; ty < BLOCK_SIZE ; ty++) {
              input_itemsets[index + max_cols * ty] = SCORE((ty+1), (tx+1));
            }
          }
        }
}
void nw_lower(int *input_itemsets, const int *reference, int max_cols, int blk, int penalty) {
  const int global_work=blk, offset_r=0, offset_c=0;
  const int block_width=(max_cols-1)/BLOCK_SIZE;
        for (int bx = 0; bx < (int)global_work; bx++) {
          int input_itemsets_l [(BLOCK_SIZE + 1) *(BLOCK_SIZE+1)];
          int reference_l [BLOCK_SIZE*BLOCK_SIZE];

          // Base elements
          int base = offset_r * max_cols + offset_c;
          int b_index_x = bx + block_width - blk;
          int b_index_y = block_width - bx - 1;
          int block_base = base + max_cols * BLOCK_SIZE * b_index_y + BLOCK_SIZE * b_index_x;

          for (int tx = 0; tx < BLOCK_SIZE; tx++) {
            int index    = block_base + tx + ( max_cols + 1 );
            int index_n  = block_base + tx + ( 1 );
            int index_w  = block_base + ( max_cols );
            int index_nw = block_base;

            if (tx == 0)
               SCORE(tx, 0) = input_itemsets[index_nw];

            for ( int ty = 0 ; ty < BLOCK_SIZE ; ty++)
               REF(ty, tx) =  reference[index + max_cols * ty];

            SCORE((tx + 1), 0) = input_itemsets[index_w + max_cols * tx];
            SCORE(0, (tx + 1)) = input_itemsets[index_n];
          }

          for( int m = 0 ; m < BLOCK_SIZE ; m++){
            for (int tx = 0; tx <= m; tx++) {
              int t_index_x =  tx + 1;
              int t_index_y =  m - tx + 1;
              SCORE(t_index_y, t_index_x) = maximum(  SCORE((t_index_y-1), (t_index_x-1)) + REF((t_index_y-1), (t_index_x-1)),
                    SCORE((t_index_y),   (t_index_x-1)) - (penalty),
                    SCORE((t_index_y-1), (t_index_x))   - (penalty));
            }
          }

          for( int m = BLOCK_SIZE - 2 ; m >=0 ; m--){
            for (int tx = 0; tx <= m; tx++) {
              int t_index_x =  tx + BLOCK_SIZE - m ;
              int t_index_y =  BLOCK_SIZE - tx;
              SCORE(t_index_y, t_index_x) = maximum( SCORE((t_index_y-1), (t_index_x-1)) + REF((t_index_y-1), (t_index_x-1)),
                    SCORE((t_index_y),   (t_index_x-1)) - (penalty),
                    SCORE((t_index_y-1), (t_index_x))   - (penalty));
            }
          }

          for (int tx = 0; tx < BLOCK_SIZE; tx++) {
            int index = block_base + tx + ( max_cols + 1 );
            for ( int ty = 0 ; ty < BLOCK_SIZE ; ty++)
              input_itemsets[index + ty * max_cols] = SCORE((ty+1), (tx+1));
          }
        }
}
