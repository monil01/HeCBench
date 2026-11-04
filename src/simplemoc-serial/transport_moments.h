#ifndef SIMPLEMOC_TRANSPORT_MOMENTS_H
#define SIMPLEMOC_TRANSPORT_MOMENTS_H
// Stable evaluation of the author paper's Eq.5/6/9 for 0 <= tau <= 1/4.
// For extra=1: int_0^ds exp[-sigma(ds-u)] u^k du.
// For extra=2: its integral over the segment endpoint.
// Expansion: ds^(k+extra) k! sum_m (-tau)^m/(k+extra+m)!.
// Sixteen terms; for the benchmark ds=.7, the geometric tail is below 5e-25.
// All production operations and stored intermediates remain binary32.
static inline float moc_moment(int k, int extra, float ds, float tau) {
  float term = 1.f;
  for (int j = k + 1; j <= k + extra; ++j) term /= (float)j;
  float sum = term;
  for (int m = 1; m < 16; ++m) {
    term *= -tau / (float)(k + extra + m);
    sum += term;
  }
  for (int j = 0; j < k + extra; ++j) sum *= ds;
  return sum;
}
#endif
