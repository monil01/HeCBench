// Source exclusive lane/window ranks are exact integer counts. Advancing a
// per-group digit cursor is their sequential stable-scatter equivalent.
static void sort_bottom_scan(const T *input,T *output,size_t size,unsigned shift,const T *offsets)
{
  size_t region=((size/4)/64)*4;
  for(size_t group=0;group<64;++group) {
    T next[16];
    for(unsigned digit=0;digit<16;++digit) next[digit]=offsets[digit*64+group];
    size_t start=group*region,stop=group==63?size:start+region;
    for(size_t i=start;i<stop;++i) {
      T value=input[i];
      output[next[(value>>shift)&15u]++]=value;
    }
  }
}

