#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <vector>
#include <numeric>
#include <math.h>
#include "kernel.h"
#include "state_io.h"
#include <cerrno>
#include <climits>
#include <cmath>
#include <memory>
// Modified for safe plain serial execution; source license in LICENSE.
#ifdef LDA_SOURCE_CONTROL
#include "source_cpu.h"
#define lda_call SourceEstep
#else
#define lda_call EstepKernel
#endif

int main(int argc, char* argv[]) try {

  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  // repeat kernel execution
  char *endparse=nullptr;errno=0;long value=strtol(argv[1],&endparse,10);
  if(errno||endparse==argv[1]||*endparse||value<1||value>INT_MAX){fprintf(stderr,"Invalid positive LDA repeat\n");return 1;}
  const int repeat=value;

  int i;
  srand(123);
  unsigned rng_calls=0;

  const int num_topics = 1000;
  const int num_words  = 10266;
  const int block_cnt  = 500;
  const int num_indptr = block_cnt; // max: num_words
  const int block_dim  = 256;
  const int num_iters  = 64;
 
  std::vector<float> alpha(num_topics);
  for (i = 0; i < num_topics; i++){alpha[i] = (float) rand() / (float) RAND_MAX;++rng_calls;}

  std::vector<float> beta(num_topics * num_words);
  for (i = 0; i < num_topics * num_words; i++){beta[i] = (float) rand() / (float) RAND_MAX;++rng_calls;}

  std::vector<float> grad_alpha(num_topics * block_cnt, 0.0f);
  std::vector<float> new_beta(num_topics * num_words, 0.0f);
  std::vector<int> h_locks(num_words, 0);
  std::vector<float> gamma (num_indptr * num_topics);

  std::vector<int> indptr (num_indptr+1, 0);
  indptr[num_indptr] = num_words-1;
  for (i = num_indptr; i >= 1; i--) {
    int t = indptr[i] - 1 - (rand() % (num_words/num_indptr));
    ++rng_calls;
    if (t < 0) break;
    indptr[i-1] = t;
  }
  const int num_cols = num_words;

  std::vector<int> cols (num_cols);
  std::vector<float> counts (num_cols);

  for (i = 0; i < num_cols; i++) {
    cols[i] = i;
    counts[i] = 0.5f; // arbitrary
  }

  float *d_alpha = alpha.data(); 
  float *d_beta = beta.data(); 
  float *d_grad_alpha = grad_alpha.data();
  float *d_new_beta = new_beta.data();
  float *d_counts = counts.data();
  int *d_locks = h_locks.data();
  int *d_cols = cols.data();
  int *d_indptr = indptr.data();

  // reset the values
  std::unique_ptr<bool[]> mask_storage(new bool[num_cols]());
  bool *d_vali=mask_storage.get();

  // gamma will be initialized in the kernel
  float *d_gamma=gamma.data();
  // Undefined initial malloc contents were overwritten by the mandatory first
  // init=true call; initialize explicitly only for defined phase0 evidence.
  // Existing gamma vector supplies zero storage and exception-safe lifetime.

  // store device results (reset losses)
  std::vector<float> train_losses(block_cnt, 0.f), vali_losses(block_cnt, 0.f);

  float *d_train_losses = train_losses.data();
  float *d_vali_losses = vali_losses.data();
  lda_dump(0,repeat,rng_calls,block_cnt,block_dim,num_topics,num_words,num_indptr,num_iters,
    d_alpha,d_beta,d_gamma,d_grad_alpha,d_new_beta,d_train_losses,d_vali_losses,
    d_cols,d_indptr,d_counts,d_vali,d_locks);

  {
    // training
    bool init_gamma = false;

    auto start = std::chrono::steady_clock::now();

    for (i = 0; i < repeat; i++) {
      init_gamma = (i == 0) ? true : false;
      lda_call(block_cnt, block_dim, 4 * num_topics,
        d_cols,
        d_indptr,
        d_vali,
        d_counts,
        init_gamma, num_cols, num_indptr, num_topics, num_iters,
        d_alpha,
        d_beta,
        d_gamma,
        d_grad_alpha,
        d_new_beta,
        d_train_losses,
        d_vali_losses,
        d_locks);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time (training): %f (s)\n", (time * 1e-9f) / repeat);
    lda_dump(1,repeat,rng_calls,block_cnt,block_dim,num_topics,num_words,num_indptr,num_iters,
      d_alpha,d_beta,d_gamma,d_grad_alpha,d_new_beta,d_train_losses,d_vali_losses,
      d_cols,d_indptr,d_counts,d_vali,d_locks);

    // validation
    for(int k=0;k<num_cols;++k)d_vali[k]=true; // Valid bool, unlike source0xff UB.

    start = std::chrono::steady_clock::now();

    for (i = 0; i < repeat; i++) {
      lda_call(block_cnt, block_dim, 4 * num_topics,
        d_cols,
        d_indptr,
        d_vali,
        d_counts,
        init_gamma, num_cols, num_indptr, num_topics, num_iters,
        d_alpha,
        d_beta,
        d_gamma,
        d_grad_alpha,
        d_new_beta,
        d_train_losses,
        d_vali_losses,
        d_locks);
    }

    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time (validation): %f (s)\n", (time * 1e-9f) / repeat);
    lda_dump(2,repeat,rng_calls,block_cnt,block_dim,num_topics,num_words,num_indptr,num_iters,
      d_alpha,d_beta,d_gamma,d_grad_alpha,d_new_beta,d_train_losses,d_vali_losses,
      d_cols,d_indptr,d_counts,d_vali,d_locks);
  }

  float total_train_loss = std::accumulate(train_losses.begin(), train_losses.end(), 0.0f);
  float total_vali_loss = std::accumulate(vali_losses.begin(), vali_losses.end(), 0.0f);
  printf("Total train and validate loss: %f %f\n", total_train_loss, total_vali_loss);
  bool finite=std::isfinite(total_train_loss)&&std::isfinite(total_vali_loss);
  for(i=0;i<num_topics*num_indptr;++i)finite=finite&&std::isfinite(d_gamma[i])&&std::isfinite(d_grad_alpha[i]);
  for(i=0;i<num_topics*num_words;++i)finite=finite&&std::isfinite(d_new_beta[i]);
  for(i=0;i<num_cols;++i)finite=finite&&d_locks[i]==0;

  if(!finite){fprintf(stderr,"LDA nonfinite state or unreleased lock\n");return 1;}
  return 0;
}catch(const std::exception &e){
  fprintf(stderr,"LDA error: %s\n",e.what());return 1;
}
