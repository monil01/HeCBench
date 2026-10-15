#include "kernels.h"

#define LIMIT -999

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include "reference.h"
#include "state_io.h"
#include "trace.h"


//global variables

int blosum62[24][24] = {
  { 4, -1, -2, -2,  0, -1, -1,  0, -2, -1, -1, -1, -1, -2, -1,  1,  0, -3, -2,  0, -2, -1,  0, -4},
  {-1,  5,  0, -2, -3,  1,  0, -2,  0, -3, -2,  2, -1, -3, -2, -1, -1, -3, -2, -3, -1,  0, -1, -4},
  {-2,  0,  6,  1, -3,  0,  0,  0,  1, -3, -3,  0, -2, -3, -2,  1,  0, -4, -2, -3,  3,  0, -1, -4},
  {-2, -2,  1,  6, -3,  0,  2, -1, -1, -3, -4, -1, -3, -3, -1,  0, -1, -4, -3, -3,  4,  1, -1, -4},
  { 0, -3, -3, -3,  9, -3, -4, -3, -3, -1, -1, -3, -1, -2, -3, -1, -1, -2, -2, -1, -3, -3, -2, -4},
  {-1,  1,  0,  0, -3,  5,  2, -2,  0, -3, -2,  1,  0, -3, -1,  0, -1, -2, -1, -2,  0,  3, -1, -4},
  {-1,  0,  0,  2, -4,  2,  5, -2,  0, -3, -3,  1, -2, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4},
  { 0, -2,  0, -1, -3, -2, -2,  6, -2, -4, -4, -2, -3, -3, -2,  0, -2, -2, -3, -3, -1, -2, -1, -4},
  {-2,  0,  1, -1, -3,  0,  0, -2,  8, -3, -3, -1, -2, -1, -2, -1, -2, -2,  2, -3,  0,  0, -1, -4},
  {-1, -3, -3, -3, -1, -3, -3, -4, -3,  4,  2, -3,  1,  0, -3, -2, -1, -3, -1,  3, -3, -3, -1, -4},
  {-1, -2, -3, -4, -1, -2, -3, -4, -3,  2,  4, -2,  2,  0, -3, -2, -1, -2, -1,  1, -4, -3, -1, -4},
  {-1,  2,  0, -1, -3,  1,  1, -2, -1, -3, -2,  5, -1, -3, -1,  0, -1, -3, -2, -2,  0,  1, -1, -4},
  {-1, -1, -2, -3, -1,  0, -2, -3, -2,  1,  2, -1,  5,  0, -2, -1, -1, -1, -1,  1, -3, -1, -1, -4},
  {-2, -3, -3, -3, -2, -3, -3, -3, -1,  0,  0, -3,  0,  6, -4, -2, -2,  1,  3, -1, -3, -3, -1, -4},
  {-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4,  7, -1, -1, -4, -3, -2, -2, -1, -2, -4},
  { 1, -1,  1,  0, -1,  0,  0,  0, -1, -2, -2,  0, -1, -2, -1,  4,  1, -3, -2, -2,  0,  0,  0, -4},
  { 0, -1,  0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1,  1,  5, -2, -2,  0, -1, -1,  0, -4},
  {-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1,  1, -4, -3, -2, 11,  2, -3, -4, -3, -2, -4},
  {-2, -2, -2, -3, -2, -1, -2, -3,  2, -1, -1, -2, -1,  3, -3, -2, -2,  2,  7, -1, -3, -2, -1, -4},
  { 0, -3, -3, -3, -1, -2, -2, -3, -3,  3,  1, -2,  1, -1, -2, -2,  0, -3, -1,  4, -3, -2, -1, -4},
  {-2, -1,  3,  4, -3,  0,  1, -1,  0, -3, -4,  0, -3, -3, -2,  0, -1, -4, -3, -3,  4,  1, -1, -4},
  {-1,  0,  0,  1, -3,  3,  4, -2,  0, -3, -3,  1, -1, -3, -1,  0, -1, -3, -2, -2,  1,  4, -1, -4},
  { 0, -1, -1, -1, -2, -1, -1, -1, -1, -1, -1, -1, -1, -1, -2,  0,  0, -2, -1, -1, -1, -1, -1, -4},
  {-4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4, -4,  1}
};

// local variables

void usage(int argc, char **argv)
{
  (void)argc;
  fprintf(stderr, "Usage: %s <max_rows/max_cols> <penalty> <repeat>\n", argv[0]);
  fprintf(stderr, "\t<dimension>  - x and y dimensions\n");
  fprintf(stderr, "\t<penalty> - penalty(positive integer)\n");
  fprintf(stderr, "\t<repeat> - the number of kernel executions\n");
  fprintf(stderr, "\t<file> - filename\n");
  exit(1);
}

static int positiveInt(const char *s) {
  errno=0; char *end=nullptr;
  long value=strtol(s,&end,10);
  if(errno || end==s || *end || value<=0 || value>INT_MAX) return 0;
  return static_cast<int>(value);
}

int main(int argc, char **argv){

  printf("WG size of kernel = %d \n", BLOCK_SIZE);

  int max_rows_t, max_cols_t, penalty_t;
  int repeat;
  // the lengths of the two sequences should be able to divided by 16.
  // And at current stage  max_rows needs to equal max_cols
  if (argc == 4)
  {
    max_rows_t = positiveInt(argv[1]);
    max_cols_t = max_rows_t;
    penalty_t = positiveInt(argv[2]);
    repeat = positiveInt(argv[3]);
  }
  else{
    usage(argc, argv);
  }

  static_assert(BLOCK_SIZE>0,"Positive source block size required");
  if(!max_rows_t || !penalty_t || !repeat || repeat>INT_MAX-100 ||
     max_rows_t%16!=0 || max_rows_t%BLOCK_SIZE!=0 ||
     (static_cast<long long>(max_rows_t)+1)*(max_rows_t+1LL)>INT_MAX ||
     2LL*max_rows_t*penalty_t+11LL*max_rows_t>INT_MAX){
    fprintf(stderr,"Positive dimension/penalty/repeat and safe integer bounds required; dimension must be a multiple of 16 and BLOCK_SIZE\n");
    exit(1);
  }

  // make constant variable to avoid kernel argument set at every loop iteration
  const int max_rows = max_rows_t + 1;
  const int max_cols = max_cols_t + 1;
  const int penalty = penalty_t;

  int *reference = (int *)malloc( max_rows * max_cols * sizeof(int) );
  // host and device results
  int *h_input_itemsets = (int *)malloc( max_rows * max_cols * sizeof(int) );
  int *input_itemsets = (int *)malloc( max_rows * max_cols * sizeof(int) );
  if(!reference || !h_input_itemsets || !input_itemsets) {
    fprintf(stderr,"Allocation failed\n");
    free(reference); free(h_input_itemsets); free(input_itemsets); return 1;
  }
  // Original DP never reads reference borders. Optional original traceback did
  // read uninitialized border ints: define only those unused DP cells to zero.
  for(int i=0;i<max_rows;++i) reference[i*max_cols]=0;
  for(int j=0;j<max_cols;++j) reference[j]=0;

  srand(7);

  //initialization
  for (int i = 0 ; i < max_cols; i++){
    for (int j = 0 ; j < max_rows; j++){
      input_itemsets[i*max_cols+j] = 0;
      h_input_itemsets[i*max_cols+j] = 0;
    }
  }

  for( int i=1; i< max_rows ; i++){    //initialize the cols
    h_input_itemsets[i*max_cols] = input_itemsets[i*max_cols] = rand() % 10 + 1;
  }

  for( int j=1; j< max_cols ; j++){    //initialize the rows
    h_input_itemsets[j] = input_itemsets[j] = rand() % 10 + 1;
  }

  for (int i = 1 ; i < max_cols; i++){
    for (int j = 1 ; j < max_rows; j++){
      reference[i*max_cols+j] = blosum62[input_itemsets[i*max_cols]][input_itemsets[j]];
    }
  }

  nwSaveSequences(input_itemsets,max_cols);

  for( int i = 1; i< max_rows ; i++)
    h_input_itemsets[i*max_cols] = input_itemsets[i*max_cols] = -i * penalty;
  for( int j = 1; j< max_cols ; j++)
    h_input_itemsets[j] = input_itemsets[j] = -j * penalty;

  nwSaveInitial(input_itemsets,reference,max_cols,penalty,repeat);

  const int worksize = max_cols - 1;
#ifdef DEBUG
  printf("worksize = %d\n", worksize);
#endif
  //these two parameters are for extension use, don't worry about it.
  const int block_width = worksize/BLOCK_SIZE ;

  {
    int warmup = 100;

    std::chrono::steady_clock::time_point start, end;

    for (int i = 0; i < warmup + repeat; i++) {

      if (i == warmup) {
        start = std::chrono::steady_clock::now();
      }

      #ifdef DEBUG
      printf("Processing upper-left matrix\n");
      #endif

      // FM-3: kernel was written for `num_teams(blk) thread_limit(BLOCK_SIZE)`.
      // Rewrite as explicit nested loops over (bx, tx) so the serial variant
      // covers the whole 2D grid instead of only (0,0).
      for(int blk = 1 ; blk <= block_width ; blk++){
        nw_upper(input_itemsets, reference, max_cols, blk, penalty);
      }

      #ifdef DEBUG
        printf("Processing lower-right matrix\n");
      #endif

      for( int blk = block_width - 1 ; blk >= 1 ; blk--){
        nw_lower(input_itemsets, reference, max_cols, blk, penalty);
      }
    }

    end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Total kernel execution time: %f (s)\n", time * 1e-9f / repeat);
  }

  // verify
  nw_host(h_input_itemsets, reference, max_cols, penalty);
  int err = memcmp(input_itemsets, h_input_itemsets, max_cols * max_rows * sizeof(int));
  printf("%s\n", err ? "FAIL" : "PASS");
  nwSaveFinal(input_itemsets,max_cols);

  int trace_error=0;
#ifdef TRACEBACK
  FILE *fpo=fopen("result.txt","w");
  if(!fpo) { perror("result.txt"); trace_error=1; }
  else {
    trace_error=nw_trace(fpo,input_itemsets,reference,max_cols,penalty);
    if(fclose(fpo)!=0) trace_error=1;
  }
#endif

  //printf("Computation Done\n");

  free(reference);
  free(input_itemsets);
  free(h_input_itemsets);
  return err || trace_error;
}

