// Source per-lane histogram and unsigned reductions, sequential equivalent.
// Region boundaries and digit-major64-group layout are unchanged.
static void sort_reduce(const T *input,size_t size,unsigned shift,T *counts)
{
  size_t region=((size/4)/64)*4;
  for(size_t group=0;group<64;++group) {
    T histogram[16]={};
    size_t start=group*region,stop=group==63?size:start+region;
    for(size_t i=start;i<stop;++i) ++histogram[(input[i]>>shift)&15u];
    for(unsigned digit=0;digit<16;++digit) counts[digit*64+group]=histogram[digit];
  }
}
