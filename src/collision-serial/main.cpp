#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>
#include <vector>

using namespace std;

namespace {

vector<int> checkDuplicates(const vector<int> &v) {
  unordered_set<int> seen;
  bool duplicate = false;
  for (int value : v) {
    if (!seen.insert(value).second) {
      duplicate = true;
      break;
    }
  }
  return vector<int>(32, duplicate ? 1 : 0);
}

unsigned int checkDuplicateMask(const vector<int> &v) {
  unsigned int mask = 0;
  unordered_set<int> seen;
  for (size_t lane = 0; lane < v.size() && lane < 32; ++lane) {
    if (!seen.insert(v[lane]).second) {
      mask |= 1u << lane;
    }
  }
  return mask;
}

void fill_values(vector<int> &v, int nd, int numDups) {
  v.clear();
  for (int i = 0; i < nd - numDups; ++i) {
    int r = 0;
    while (true) {
      r = rand();
      bool found = false;
      for (int existing : v) {
        if (existing == r) {
          found = true;
          break;
        }
      }
      if (!found) break;
    }
    v.push_back(r);
  }

  for (int i = 0; i < numDups; ++i) {
    v.push_back(v[0]);
  }
}

void test_collision(const int nd) {
  for (int numDups = 0; numDups < nd; ++numDups) {
    vector<int> v;
    fill_values(v, nd, numDups);
    assert(nd == static_cast<int>(v.size()));
    auto dupCheck = checkDuplicates(v);
    for (auto dup : dupCheck) {
      assert((numDups > 0) == static_cast<bool>(dup));
    }
  }
}

void test_collisionMask(const int nd) {
  for (int numDups = 0; numDups < nd; ++numDups) {
    vector<int> v;
    fill_values(v, nd, numDups);
    assert(nd == static_cast<int>(v.size()));

    auto mask = checkDuplicateMask(v);
    auto expected = numDups > 0 ? 0xffffffffU << (nd - numDups) : 0;
    if (expected != mask) {
      printf("Error: numDups=%d expected=%x mask=%x\n", numDups, expected,
             mask);
      assert(false);
    }
  }
}

}  // namespace

int main(int argc, char *argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  srand(123);
  const int num_dup = 32;
  const int repeat = atoi(argv[1]);

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) test_collision(num_dup);
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  printf("Average execution time of the function test_collision: %f (us)\n",
         time * 1e-3f / repeat);

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) test_collisionMask(num_dup);
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
             .count();
  printf("Average execution time of the function test_collisionMask: %f (us)\n",
         time * 1e-3f / repeat);

  return 0;
}
