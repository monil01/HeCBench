#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define EMPTY -1

struct QueenRoot {
  unsigned int control;
  std::array<int8_t, 12> board;
};

static bool still_legal(const char* board, int r)
{
  for (int i = 0; i < r; ++i) {
    if (board[i] == board[r]) return false;
  }
  int ld = board[r];
  int rd = board[r];
  for (int i = r - 1; i >= 0; --i) {
    --ld;
    ++rd;
    if (board[i] == ld || board[i] == rd) return false;
  }
  return true;
}

static void handle_prefix(std::vector<QueenRoot>& roots,
                          unsigned int flag,
                          const char* board,
                          int initial_depth)
{
  QueenRoot root{};
  root.control = flag;
  root.board.fill(0);
  for (int i = 0; i < initial_depth; ++i) {
    root.board[i] = board[i];
  }
  roots.push_back(root);
}

static unsigned long long make_prefixes(int size,
                                        int initial_depth,
                                        unsigned long long* tree_size,
                                        std::vector<QueenRoot>& roots)
{
  unsigned int flag = 0;
  char board[20];
  for (int i = 0; i < size; ++i) board[i] = EMPTY;

  int level = 0;
  unsigned long long local_tree = 0;

  do {
    board[level]++;
    unsigned int bit_test = 1u << board[level];

    if (board[level] == size) {
      board[level] = EMPTY;
    } else if (still_legal(board, level) && !(flag & bit_test)) {
      flag |= 1u << board[level];
      level++;
      ++local_tree;
      if (level == initial_depth) {
        handle_prefix(roots, flag, board, initial_depth);
      } else {
        continue;
      }
    } else {
      continue;
    }

    level--;
    flag &= ~(1u << board[level]);
  } while (level >= 0);

  *tree_size = local_tree;
  return roots.size();
}

static void dfs_root(int size,
                     int initial_depth,
                     const QueenRoot& root,
                     unsigned long long* tree_size,
                     unsigned long long* solutions)
{
  unsigned int flag = root.control;
  unsigned int bit_test = 0;
  char board[20];
  for (int i = 0; i < size; ++i) board[i] = EMPTY;
  for (int i = 0; i < initial_depth; ++i) board[i] = root.board[i];

  int depth = initial_depth;
  unsigned long long local_tree = 0;
  unsigned long long local_solutions = 0;

  do {
    board[depth]++;
    bit_test = 1u << board[depth];
    if (board[depth] == size) {
      board[depth] = EMPTY;
    } else if (!(flag & bit_test) && still_legal(board, depth)) {
      ++local_tree;
      flag |= 1u << board[depth];
      depth++;
      if (depth == size) {
        ++local_solutions;
      } else {
        continue;
      }
    } else {
      continue;
    }
    depth--;
    flag &= ~(1u << board[depth]);
  } while (depth >= initial_depth);

  *tree_size = local_tree;
  *solutions = local_solutions;
}

static void nqueens(short size,
                    int initial_depth,
                    const std::vector<QueenRoot>& roots,
                    std::vector<unsigned long long>& tree_sizes,
                    std::vector<unsigned long long>& solutions,
                    int repeat)
{
  std::printf("\n### Regular BP-DFS search. ###\n");

  auto start = std::chrono::steady_clock::now();
  for (int r = 0; r < repeat; ++r) {
    for (size_t i = 0; i < roots.size(); ++i) {
      dfs_root(size, initial_depth, roots[i], &tree_sizes[i], &solutions[i]);
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);
}

int main(int argc, char* argv[])
{
  if (argc != 4) {
    std::printf("Usage: %s <size> <initial depth> <repeat>\n", argv[0]);
    return 1;
  }

  const short size = std::atoi(argv[1]);
  const int initial_depth = std::atoi(argv[2]);
  const int repeat = std::atoi(argv[3]);
  if (size <= 0 || size > 20 || initial_depth <= 0 || initial_depth >= size || repeat <= 0) {
    std::fprintf(stderr, "invalid arguments\n");
    return 1;
  }

  std::printf("\n### Initial depth: %d - Size: %d:", initial_depth, size);

  unsigned long long tree_size = 0;
  unsigned long long total_solutions = 0;
  std::vector<QueenRoot> roots;
  roots.reserve(1024);

  unsigned long long n_explorers = make_prefixes(size, initial_depth, &tree_size, roots);
  std::vector<unsigned long long> subtree_sizes(n_explorers);
  std::vector<unsigned long long> solutions(n_explorers);

  nqueens(size, initial_depth, roots, subtree_sizes, solutions, repeat);

  std::printf("\nTree size: %llu", tree_size);

  for (unsigned long long i = 0; i < n_explorers; ++i) {
    if (solutions[i] > 0) total_solutions += solutions[i];
    if (subtree_sizes[i] > 0) tree_size += subtree_sizes[i];
  }

  std::printf("\nNumber of solutions found: %llu \nTree size: %llu\n",
              total_solutions, tree_size);

  if (size == 15 && initial_depth == 7) {
    if (total_solutions == 2279184ULL && tree_size == 171129071ULL) {
      std::printf("PASS\n");
    } else {
      std::printf("FAIL\n");
      return 2;
    }
  } else if (size == 12) {
    if (total_solutions == 14200ULL) {
      std::printf("PASS\n");
    } else {
      std::printf("FAIL\n");
      return 2;
    }
  }

  return 0;
}
