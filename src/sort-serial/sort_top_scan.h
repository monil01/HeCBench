// Exact exclusive group offsets plus the lower-digit global seed.
// Unsigned additions never exceed the original input element count.
static void sort_top_scan(T *counts)
{
  T seed=0;
  for(unsigned digit=0;digit<16;++digit) for(unsigned group=0;group<64;++group) {
    size_t index=digit*64+group;
    T count=counts[index];
    counts[index]=seed;
    seed+=count;
  }
}

