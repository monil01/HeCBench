#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define NIL -1
#define MASK 0xFFFFFFFF
static_assert(sizeof(long)==8 && (-1L>>32)==-1L,"LP64 signed packed nodes");

static void ordered_list(std::vector<int>& next) {
  int i;
  const int nElems = (int)next.size();
  for (i = 0; i < nElems - 1; i++) {
    next[i] = i + 1;
  }
  next[i] = NIL;
}

static void random_list(std::vector<int>& next) {
  srand(123);
  int nElems = (int)next.size();
  std::vector<bool> freeList(nElems);
  for (int i = 0; i < nElems; i++) {
    freeList[i] = true;
  }

  const int nil = rand() % (nElems - 1) + 1;
  freeList[nil] = false;
  next[nil] = NIL;
  int prev_pos = nil;

  while (--nElems > 1) {
    int pos;
    do {
      pos = rand() % ((int)next.size() - 1) + 1;
    } while (freeList[pos] == false);
    freeList[pos] = false;
    next[pos] = prev_pos;
    prev_pos = pos;
  }
  next[0] = prev_pos;
}

static void wyllie(std::vector<long>& list) {
  const int size = (int)list.size();
  std::vector<long> old_list(size);

  bool changed = true;
  while (changed) {
    changed = false;
    old_list = list;

    for (int index = 0; index < size; index++) {
      const long node = old_list[index];
      const long node_next = node >> 32;
      if (node_next != NIL) {
        const long next = old_list[node_next];
        if ((next >> 32) != NIL) {
          long temp = node & MASK;
          temp += next & MASK;
          temp += (next >> 32) << 32;
          list[index] = temp;
          changed = true;
        }
      }
    }
  }
}

int main(int argc, char* argv[]) {
  if (argc != 4) {
    printf("Usage: ./%s <list size> <0 or 1> <repeat>", argv[0]);
    printf("0 and 1 indicate an ordered list and a random list, respectively\n");
    exit(-1);
  }

  const int elems = atoi(argv[1]);
  const int setRandomList = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  std::vector<int> next(elems);
  std::vector<int> rank(elems);
  std::vector<long> list(elems);
  std::vector<long> d_res(elems);
  std::vector<long> h_res(elems);

  if (setRandomList) {
    random_list(next);
  } else {
    ordered_list(next);
  }

  for (int i = 0; i < elems; i++) {
    rank[i] = next[i] == NIL ? 0 : 1;
  }

  for (int i = 0; i < elems; i++) {
    // Primary packs successor into the high32 bits; NIL=-1 has rank0.
    // Multiplication is representable for every int successor, including NIL.
    list[i] = static_cast<long>(next[i])*4294967296L + rank[i];
  }

  double time = 0.0;
  std::vector<long> work(elems);
  for (int i = 0; i <= repeat; i++) {
    work = list;

    const auto start = std::chrono::steady_clock::now();
    wyllie(work);
    const auto end = std::chrono::steady_clock::now();
    if (i > 0) {
      time +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
              .count();
    }
  }

  printf("Average kernel execution time: %f (ms)\n",
         (time * 1e-6f) / repeat);

  for (int i = 0; i < elems; i++) {
    d_res[i] = work[i] & MASK;
  }

  h_res[0] = elems - 1;
  int i = 0;
  for (int r = 1; r < elems; r++) {
    h_res[next[i]] = elems - 1 - r;
    i = next[i];
  }

#ifdef DEBUG
  printf("Ranks:\n");
  for (i = 0; i < elems; i++) {
    printf("%d: %ld %ld\n", i, h_res[i], d_res[i]);
  }
#endif

  printf("%s\n", (h_res == d_res) ? "PASS" : "FAIL");

  return 0;
}
