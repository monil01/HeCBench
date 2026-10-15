#include "distance.h"
uint64_t haversine_calls=0,haversine_evaluations=0;
// Literal original FP64 point body, no cached distances or altered constants.
void distance_once(const double4 *loc,double *dist,int n) {
  ++haversine_calls;
      for (int p = 0; p < n; p++) {
        ++haversine_evaluations;
        auto ay = loc[p].x * DEGREE_TO_RADIAN;  // a_lat
        auto ax = loc[p].y * DEGREE_TO_RADIAN;  // a_lon
        auto by = loc[p].z * DEGREE_TO_RADIAN;  // b_lat
        auto bx = loc[p].w * DEGREE_TO_RADIAN;  // b_lon

        // haversine formula
        auto x        = (bx - ax) / 2.0;
        auto y        = (by - ay) / 2.0;
        auto sinysqrd = sin(y) * sin(y);
        auto sinxsqrd = sin(x) * sin(x);
        auto scale    = cos(ay) * cos(by);
        dist[p] = 2.0 * EARTH_RADIUS_KM * asin(sqrt(sinysqrd + sinxsqrd * scale));
      }
}
