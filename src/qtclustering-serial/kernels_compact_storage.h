#ifndef _KERNELS_COMPACT_STORAGE_H_
#define _KERNELS_COMPACT_STORAGE_H_

#define COMPUTE_DIAMETER_WITH_POINT( _CAND_PNT_, _CURR_DIST_TO_CLUST_, _I_ ) \
    if( (_CAND_PNT_) < 0 ){\
        break;\
    }\
do{\
    int tmp_index = (_I_)*curThreadCount+tid;\
    if( (_CAND_PNT_) == seed_point ){\
        break;\
    }\
    _CURR_DIST_TO_CLUST_ = dist_to_clust[ tmp_index ];\
    /* if "_CAND_PNT_" is too far away, or already in Ai_mask, or in clustered_points, ignore it. */\
    if( (_CURR_DIST_TO_CLUST_ > threshold) || (0 != Ai_mask[(_CAND_PNT_)]) || (0 != clustered_pnts_mask[(_CAND_PNT_)]) ){ \
        _CAND_PNT_ = seed_point; /* This is so we don't do the lookup again. */\
        break;\
    }\
    dist_to_new_point = threshold+1;\
    /* Find _CAND_PNT_ in the neighborhood of the latest_point.*/\
    for(int j=last_index_checked; j<max_degree; j++){\
        int tmp_pnt = indr_mtrx[ latest_p_off + j ];\
        if( (tmp_pnt > (_CAND_PNT_)) || (tmp_pnt < 0) ){\
            last_index_checked = j;\
            break;\
        }\
        if( tmp_pnt == (_CAND_PNT_) ){\
                dist_to_new_point = compact_storage_dist_matrix[ latest_p_off + j ];\
            break;\
        }\
    }\
\
    /* See if the distance of "_CAND_PNT_" to the "latest_point" is larger */\
    /* than the previous, cached distance of "_CAND_PNT_" to the cluster.  */\
    if(dist_to_new_point > _CURR_DIST_TO_CLUST_){\
        diameter = dist_to_new_point;\
        dist_to_clust[ tmp_index ] = diameter;\
    }else{\
        diameter = _CURR_DIST_TO_CLUST_;\
    }\
\
    /* The point that leads to the cluster with the smallest diameter is the closest point */\
    if( diameter < min_dist ){\
        min_dist = diameter;\
        point_index = (_CAND_PNT_);\
    }\
}while(0)



#define FETCH_POINT( _CAND_PNT_ , _I_ )\
{\
    int tmp_index = (_I_)*curThreadCount+tid;\
    if( tmp_index >= max_degree ){\
        break;\
    }\
    _CAND_PNT_ = indr_mtrx[ seed_p_off + tmp_index ];\
    if( (_CAND_PNT_) < 0 ){\
        break;\
    }\
}

int generate_candidate_cluster_compact_storage(
float* dist_array, int* point_index_array, const int seed_point,
const int degree, char *Ai_mask, float *compact_storage_dist_matrix,
char *clustered_pnts_mask, int *indr_mtrx, float *dist_to_clust,
const int point_count, const int N0, const int max_degree,
int *candidate_cluster, const float threshold)
{
    (void)degree;
    const int curThreadCount = THREADSPERBLOCK;
    const int seed_p_off = seed_point * max_degree;
    int prefetched[THREADSPERBLOCK][12];
    // Source cleanup and register-prefetch phases, across every logical lane.
    for (int tid=0; tid<curThreadCount; ++tid) {
        for (int i=0; i+tid<N0; i+=curThreadCount) Ai_mask[i+tid]=0;
        for (int i=0; i+tid<max_degree; i+=curThreadCount) dist_to_clust[i+tid]=0;
        for (int i=0; i<12; ++i) prefetched[tid][i]=-1;
        int &cand_pnt_0 = prefetched[tid][0];
        int &cand_pnt_1 = prefetched[tid][1];
        int &cand_pnt_2 = prefetched[tid][2];
        int &cand_pnt_3 = prefetched[tid][3];
        int &cand_pnt_4 = prefetched[tid][4];
        int &cand_pnt_5 = prefetched[tid][5];
        int &cand_pnt_6 = prefetched[tid][6];
        int &cand_pnt_7 = prefetched[tid][7];
        int &cand_pnt_8 = prefetched[tid][8];
        int &cand_pnt_9 = prefetched[tid][9];
        int &cand_pnt_10 = prefetched[tid][10];
        int &cand_pnt_11 = prefetched[tid][11];
        do {
            FETCH_POINT(cand_pnt_0, 0);
            FETCH_POINT(cand_pnt_1, 1);
            FETCH_POINT(cand_pnt_2, 2);
            FETCH_POINT(cand_pnt_3, 3);
            FETCH_POINT(cand_pnt_4, 4);
            FETCH_POINT(cand_pnt_5, 5);
            FETCH_POINT(cand_pnt_6, 6);
            FETCH_POINT(cand_pnt_7, 7);
            FETCH_POINT(cand_pnt_8, 8);
            FETCH_POINT(cand_pnt_9, 9);
            FETCH_POINT(cand_pnt_10, 10);
            FETCH_POINT(cand_pnt_11, 11);
        } while (0);
    }
    Ai_mask[seed_point]=1;
    if (candidate_cluster) candidate_cluster[0]=seed_point;
    int cnt=1, latest_point=seed_point;
    bool flag=true;
    while (cnt<point_count && flag) {
        // Each lane keeps its own sorted-neighbor cursor, minimum, and twelve
        // persistent candidate registers. Finish all lanes before reduction.
        for (int tid=0; tid<curThreadCount; ++tid) {
        int &cand_pnt_0 = prefetched[tid][0];
        int &cand_pnt_1 = prefetched[tid][1];
        int &cand_pnt_2 = prefetched[tid][2];
        int &cand_pnt_3 = prefetched[tid][3];
        int &cand_pnt_4 = prefetched[tid][4];
        int &cand_pnt_5 = prefetched[tid][5];
        int &cand_pnt_6 = prefetched[tid][6];
        int &cand_pnt_7 = prefetched[tid][7];
        int &cand_pnt_8 = prefetched[tid][8];
        int &cand_pnt_9 = prefetched[tid][9];
        int &cand_pnt_10 = prefetched[tid][10];
        int &cand_pnt_11 = prefetched[tid][11];
            int cand_pnt_i=-1;
            float curr_dist_to_clust_i;
            float curr_dist_to_clust_0;
            float curr_dist_to_clust_1;
            float curr_dist_to_clust_2;
            float curr_dist_to_clust_3;
            float curr_dist_to_clust_4;
            float curr_dist_to_clust_5;
            float curr_dist_to_clust_6;
            float curr_dist_to_clust_7;
            float curr_dist_to_clust_8;
            float curr_dist_to_clust_9;
            float curr_dist_to_clust_10;
            float curr_dist_to_clust_11;
            int point_index=-1;
            float min_dist=3*threshold;
            int last_index_checked=0;
            float diameter, dist_to_new_point;
            const int latest_p_off=latest_point*max_degree;
        do{
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_0,  curr_dist_to_clust_0,  0 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_1,  curr_dist_to_clust_1,  1 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_2,  curr_dist_to_clust_2,  2 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_3,  curr_dist_to_clust_3,  3 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_4,  curr_dist_to_clust_4,  4 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_5,  curr_dist_to_clust_5,  5 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_6,  curr_dist_to_clust_6,  6 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_7,  curr_dist_to_clust_7,  7 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_8,  curr_dist_to_clust_8,  8 );
            COMPUTE_DIAMETER_WITH_POINT(  cand_pnt_9,  curr_dist_to_clust_9,  9 );
            COMPUTE_DIAMETER_WITH_POINT( cand_pnt_10, curr_dist_to_clust_10, 10 );
            COMPUTE_DIAMETER_WITH_POINT( cand_pnt_11, curr_dist_to_clust_11, 11 );
        }while(0);

        // different threads might exit this loop at different times, so let them catch up.

        // The following loop implements the "find point pj s.t. diameter(Ai && pj) is minimum"
        for(int i=12; i*curThreadCount+tid < max_degree; i++){
            FETCH_POINT( cand_pnt_i, i );
            COMPUTE_DIAMETER_WITH_POINT( cand_pnt_i, curr_dist_to_clust_i, i );
        }


            dist_array[tid]=min_dist;
            point_index_array[tid]=point_index;
        }
        // Literal source tie rule: equal distance chooses the smaller index.
        float min_dist=dist_array[0];
        for (int j=1; j<curThreadCount; ++j) {
            float dist=dist_array[j];
            if ((dist<min_dist) ||
                (dist==min_dist && point_index_array[j]<point_index_array[0])) {
                min_dist=dist;
                point_index_array[0]=point_index_array[j];
            }
        }
        if (min_dist>threshold) point_index_array[0]=-1;
        const int min_G_index=point_index_array[0];
        if (min_G_index>=0) {
            Ai_mask[min_G_index]=1;
            if (candidate_cluster) candidate_cluster[cnt]=min_G_index;
            latest_point=min_G_index;
            ++cnt;
        } else flag=false;
    }
    return cnt;
}
#endif
