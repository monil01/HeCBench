/** Scalar serialization of the original OMP/CUDA tiled KNN stages.
 * Original attribution: Vincent Garcia kNN-CUDA; modified Christopher B. Choy,
 * 12/23/2016. See the retained original source notice in main.cpp.
 */
#include <cmath>
#include "knn_kernels.h"
#define BLOCK_DIM 16

void knn_distance(const float *ref, int ref_nb, const float *query, int query_nb,
                  int dim, float *dist) {
  // Preserve the original OMP launch count, including its harmless extra teams.
  const int teams=(ref_nb+15)*(query_nb+15)/256;
  for (int team=0; team<teams; ++team) {
    float shared_A[BLOCK_DIM*BLOCK_DIM];
    float shared_B[BLOCK_DIM*BLOCK_DIM];
    float ssd[BLOCK_DIM*BLOCK_DIM]={};
    const int begin_A=BLOCK_DIM*(team/((query_nb+15)/16));
    const int begin_B=BLOCK_DIM*(team%((query_nb+15)/16));
    const int step_A=BLOCK_DIM*ref_nb;
    const int step_B=BLOCK_DIM*query_nb;
    const int end_A=begin_A+(dim-1)*ref_nb;
    for (int a=begin_A,b=begin_B; a<=end_A; a+=step_A,b+=step_B) {
      // Shared publication: all 256 source lanes load before any consumes.
      for (int tid=0; tid<256; ++tid) {
        const int tx=tid%16,ty=tid/16;
        const int cond0=(begin_A+tx<ref_nb);
        const int cond1=(begin_B+tx<query_nb);
        if (a/ref_nb+ty<dim) {
          shared_A[ty*BLOCK_DIM+tx]=cond0 ? ref[a+ref_nb*ty+tx] : 0;
          shared_B[ty*BLOCK_DIM+tx]=cond1 ? query[b+query_nb*ty+tx] : 0;
        } else {
          shared_A[ty*BLOCK_DIM+tx]=0;
          shared_B[ty*BLOCK_DIM+tx]=0;
        }
      }
      for (int tid=0; tid<256; ++tid) {
        const int tx=tid%16,ty=tid/16;
        const int cond1=(begin_B+tx<query_nb);
        const int cond2=(begin_A+ty<ref_nb);
        if (cond2 && cond1) {
          for (int k=0; k<BLOCK_DIM; ++k) {
            float tmp=shared_A[k*BLOCK_DIM+ty]-shared_B[k*BLOCK_DIM+tx];
            ssd[tid]+=tmp*tmp;
          }
        }
      }
      // All source lanes finish consumption before the next publication.
    }
    for (int tid=0; tid<256; ++tid) {
      const int tx=tid%16,ty=tid/16;
      if (begin_A+ty<ref_nb && begin_B+tx<query_nb)
        dist[(begin_A+ty)*query_nb+begin_B+tx]=ssd[tid];
    }
  }
}

void knn_select(float *dist,int *ind,int ref_nb,int query_nb,int k) {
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

void knn_sqrt(float *dist,int query_nb,int k) {
  for (unsigned int i=0; i<(unsigned int)(query_nb*k); ++i)
    dist[i]=sqrtf(dist[i]);
}

void knn_pipeline(const float *ref,int ref_nb,const float *query,int query_nb,
                  int dim,int k,float *dist,int *ind) {
  knn_distance(ref,ref_nb,query,query_nb,dim,dist);
  knn_select(dist,ind,ref_nb,query_nb,k);
  knn_sqrt(dist,query_nb,k);
}
