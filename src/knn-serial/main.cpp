/** Modifed version of knn-CUDA from https://github.com/vincentfpgarcia/kNN-CUDA
 * The modifications are
 *      removed texture memory usage
 *      removed split query KNN computation
 *      added feature extraction with bilinear interpolation
 *
 * Last modified by Christopher B. Choy <chrischoy@ai.stanford.edu> 12/23/2016
 */

// Includes
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include "knn_kernels.h"

// Constants used by the program
#define BLOCK_DIM 16

//-----------------------------------------------------------------------------------------------//
//                                   K-th NEAREST NEIGHBORS //
//-----------------------------------------------------------------------------------------------//

float compute_distance(const float *ref, int ref_nb, const float *query,
                       int query_nb, int dim, int ref_index, int query_index) {
  float sum = 0.f;
  for (int d = 0; d < dim; ++d) {
    const float diff =
        ref[d * ref_nb + ref_index] - query[d * query_nb + query_index];
    sum += diff * diff;
  }
  return sqrtf(sum);
}

void modified_insertion_sort(float *dist, int *index, int length, int k) {

  // Initialise the first index
  index[0] = 0;

  // Go through all points
  for (int i = 1; i < length; ++i) {

    // Store current distance and associated index
    float curr_dist = dist[i];
    int curr_index = i;

    // Skip the current value if its index is >= k and if it's higher the k-th
    // slready sorted mallest value
    if (i >= k && curr_dist >= dist[k - 1]) {
      continue;
    }

    // Shift values (and indexes) higher that the current distance to the right
    int j = i < k - 1 ? i : k-1;
    while (j > 0 && dist[j - 1] > curr_dist) {
      dist[j] = dist[j - 1];
      index[j] = index[j - 1];
      --j;
    }

    // Write the current distance and index at their position
    dist[j] = curr_dist;
    index[j] = curr_index;
  }
}

bool knn_serial(const float *ref, int ref_nb, const float *query, int query_nb,
           int dim, int k, float *knn_dist, int *knn_index) {
  // Allocate local array to store all the distances / indexes for a given query
  // point
  float *dist = (float *)malloc(ref_nb * sizeof(float));
  int *index = (int *)malloc(ref_nb * sizeof(int));

  // Allocation checks
  if (!dist || !index) {
    printf("Memory allocation error\n");
    free(dist);
    free(index);
    return false;
  }

  // Process one query point at the time
  for (int i = 0; i < query_nb; ++i) {

    // Compute all distances / indexes
    for (int j = 0; j < ref_nb; ++j) {
      dist[j] = compute_distance(ref, ref_nb, query, query_nb, dim, j, i);
      index[j] = j;
    }

    // Sort distances / indexes
    modified_insertion_sort(dist, index, ref_nb, k);

    // Copy k smallest distances and their associated index
    for (int j = 0; j < k; ++j) {
      knn_dist[j * query_nb + i] = dist[j];
      knn_index[j * query_nb + i] = index[j];
    }
  }

  // Memory clean-up
  free(dist);
  free(index);
  return true;
}

#ifndef KNN_NO_MAIN
int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  char *end_arg;
  errno=0;
  long requested=strtol(argv[1],&end_arg,10);
  if (errno || !argv[1][0] || *end_arg || requested<=0 || requested>INT_MAX) {
    fprintf(stderr,"Repeat must be a positive integer no larger than INT_MAX.\n");
    return 1;
  }
  const int iterations = requested;

  float *ref;          // Pointer to reference point array
  float *query;        // Pointer to query point array
  float *dist;         // Pointer to distance array
  int *ind;            // Pointer to index array
  int ref_nb = 4096;   // Reference point number, max=65535
  int query_nb = 4096; // Query point number,     max=65535
  int dim = 68;        // Dimension of points
  int k = 20;          // Nearest neighbors to consider
  int c_iterations = 1;
  int i;
  const float precision = 0.001f; // distance error max
  int nb_correct_precisions = 0;
  int nb_correct_indexes = 0;
  // Memory allocation
  ref = (float *)malloc(ref_nb * dim * sizeof(float));
  query = (float *)malloc(query_nb * dim * sizeof(float));
  //dist = (float *)malloc(query_nb * k * sizeof(float));
  dist = (float *)malloc(query_nb * ref_nb * sizeof(float));
  ind = (int *)malloc(query_nb * k * sizeof(int));
  if (!ref || !query || !dist || !ind) {
    fprintf(stderr,"Memory allocation error\n");
    free(ref);free(query);free(dist);free(ind);
    return 1;
  }

  // Init
  srand(2);
  for (i = 0; i < ref_nb * dim; i++)
    ref[i] = (float)rand() / (float)RAND_MAX;
  for (i = 0; i < query_nb * dim; i++)
    query[i] = (float)rand() / (float)RAND_MAX;

  // Display informations
  printf("Number of reference points      : %6d\n", ref_nb);
  printf("Number of query points          : %6d\n", query_nb);
  printf("Dimension of points             : %4d\n", dim);
  printf("Number of neighbors to consider : %4d\n", k);
  printf("Processing kNN search           :\n");

  float *knn_dist = (float *)malloc(query_nb * k * sizeof(float));
  int *knn_index = (int *)malloc(query_nb * k * sizeof(int));
  if (!knn_dist || !knn_index) {
    fprintf(stderr,"Memory allocation error\n");
    free(ref);free(query);free(dist);free(ind);free(knn_dist);free(knn_index);
    return 1;
  }
  printf("Ground truth computation in progress...\n\n");
  if (!knn_serial(ref, ref_nb, query, query_nb, dim, k, knn_dist, knn_index)) {
    free(ref);
    free(query);
    free(dist);
    free(ind);
    free(knn_dist);
    free(knn_index);
    return EXIT_FAILURE;
  }

  printf("On CPU: \n");
  auto start = std::chrono::steady_clock::now();
  for (i = 0; i < c_iterations; i++) {
    knn_serial(ref, ref_nb, query, query_nb, dim, k, dist, ind);
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf(" done in %f s for %d iterations (%f s by iteration)\n", time * 1e-9,
         c_iterations, time * 1e-9 / (c_iterations));

  printf("On serial tiled kernels: \n");
  start = std::chrono::steady_clock::now();
  for (i = 0; i < iterations; i++) {
    knn_pipeline(ref,ref_nb,query,query_nb,dim,k,dist,ind);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf(" done in %f s for %d iterations (%f s by iteration)\n", time * 1e-9,
         iterations, time * 1e-9 / iterations);

  for (int i = 0; i < query_nb * k; ++i) {
    if (fabs(dist[i] - knn_dist[i]) <= precision) {
      nb_correct_precisions++;
    }
    if (ind[i] == knn_index[i]) {
      nb_correct_indexes++;
    }
  }

  float precision_accuracy = nb_correct_precisions / ((float)query_nb * k);
  float index_accuracy = nb_correct_indexes / ((float)query_nb * k);
  printf("Precision accuracy %f\nIndex accuracy %f\n", precision_accuracy, index_accuracy);
  printf("%s\n", (precision_accuracy == 1.f) ? "PASS" : "FAIL");

  // Complete actual-state capture is optional and outside both timed regions.
  const char *capture=getenv("KNN_CAPTURE");
  bool capture_ok=true;
  if (capture) {
    FILE *file=fopen(capture,"wb");
    if (!file) capture_ok=false;
    else {
      const int header[5]={ref_nb,query_nb,dim,k,iterations};
      capture_ok &= fwrite(header,sizeof(int),5,file)==5;
      capture_ok &= fwrite(ref,sizeof(float),ref_nb*dim,file)==(size_t)(ref_nb*dim);
      capture_ok &= fwrite(query,sizeof(float),query_nb*dim,file)==(size_t)(query_nb*dim);
      capture_ok &= fwrite(knn_dist,sizeof(float),query_nb*k,file)==(size_t)(query_nb*k);
      capture_ok &= fwrite(knn_index,sizeof(int),query_nb*k,file)==(size_t)(query_nb*k);
      capture_ok &= fwrite(dist,sizeof(float),query_nb*ref_nb,file)==(size_t)(query_nb*ref_nb);
      capture_ok &= fwrite(ind,sizeof(int),query_nb*k,file)==(size_t)(query_nb*k);
      if (fclose(file)!=0) capture_ok=false;
    }
    if (!capture_ok) fprintf(stderr,"KNN capture failed\n");
  }

  free(ind);
  free(dist);
  free(query);
  free(ref);
  free(knn_dist);
  free(knn_index);
  return precision_accuracy==1.f && capture_ok ? 0 : 1;
}
#endif
