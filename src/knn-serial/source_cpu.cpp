// Validation-only literal original OMP CPU routines (Garcia/Choy attribution
// retained in main.cpp), renamed to avoid sharing production implementation.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#define compute_distance source_compute_distance
#define modified_insertion_sort source_insertion_sort
#define knn_serial source_knn_serial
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
#undef compute_distance
#undef modified_insertion_sort
#undef knn_serial

// Original CUDA/OMP column selection, with launch replaced by column loop.
void source_select(float *dist,int *ind,int ref_nb,int query_nb,int k) {
      // Kernel 2: Sort each column
      for (unsigned int xIndex = 0; xIndex < query_nb; xIndex++) {
        // Pointer shift, initialization, and max value
        float* p_dist = &dist[xIndex];
        int* p_ind = &ind[xIndex];
        float max_dist = p_dist[0];
        p_ind[0] = 0;
      
        // Part 1 : sort kth firt elementZ
        for (int l = 1; l < k; l++) {
          int curr_row = l * query_nb;
          float curr_dist = p_dist[curr_row];
          if (curr_dist < max_dist) {
            int i = l - 1;
            for (int a = 0; a < l - 1; a++) {
              if (p_dist[a * query_nb] > curr_dist) {
                i = a;
                break;
              }
            }
            for (int j = l; j > i; j--) {
              p_dist[j * query_nb] = p_dist[(j - 1) * query_nb];
              p_ind[j * query_nb] = p_ind[(j - 1) * query_nb];
            }
            p_dist[i * query_nb] = curr_dist;
            p_ind[i * query_nb] = l;
          } else {
            p_ind[l * query_nb] = l;
          }
          max_dist = p_dist[curr_row];
        }
      
        // Part 2 : insert element in the k-th first lines
        int max_row = (k - 1) * query_nb;
        for (int l = k; l < ref_nb; l++) {
          float curr_dist = p_dist[l * query_nb];
          if (curr_dist < max_dist) {
            int i = k - 1;
            for (int a = 0; a < k - 1; a++) {
              if (p_dist[a * query_nb] > curr_dist) {
                i = a;
                break;
              }
            }
            for (int j = k - 1; j > i; j--) {
              p_dist[j * query_nb] = p_dist[(j - 1) * query_nb];
              p_ind[j * query_nb] = p_ind[(j - 1) * query_nb];
            }
            p_dist[i * query_nb] = curr_dist;
            p_ind[i * query_nb] = l;
            max_dist = p_dist[max_row];
          }
        }
      }
      

}
