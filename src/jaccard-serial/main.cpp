#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using namespace std;

using vtype = float;
using matrix = vector<vector<vtype>>;

template <typename T>
void jaccard_weight(const int iteration, const int n, const int e,
                    const int *csr_ptr, const int *csr_ind,
                    const T *csr_val, bool weighted) {
  const T gamma = static_cast<T>(0.46);
  vector<T> weight_i(e);
  vector<T> weight_s(e);
  vector<T> weight_j(e);
  vector<T> work(n);

  auto start = std::chrono::steady_clock::now();
  for (int iter = 0; iter < iteration; ++iter) {
    for (int j = 0; j < e; ++j) {
      weight_j[j] = weighted ? static_cast<T>(j + 1) / e : static_cast<T>(1);
      weight_i[j] = static_cast<T>(0);
    }

    for (int row = 0; row < n; ++row) {
      T sum = 0;
      for (int p = csr_ptr[row]; p < csr_ptr[row + 1]; ++p) {
        sum += weighted ? weight_j[csr_ind[p]] : static_cast<T>(1);
      }
      work[row] = sum;
    }

    for (int row = 0; row < n; ++row) {
      for (int j = csr_ptr[row]; j < csr_ptr[row + 1]; ++j) {
        int col = csr_ind[j];
        weight_s[j] = work[row] + work[col];

        int Ni = csr_ptr[row + 1] - csr_ptr[row];
        int Nj = csr_ptr[col + 1] - csr_ptr[col];
        int ref = (Ni < Nj) ? row : col;
        int cur = (Ni < Nj) ? col : row;
        int i_ptr = csr_ptr[ref];
        int j_ptr = csr_ptr[cur];
        int ref_end = csr_ptr[ref + 1];
        int cur_end = csr_ptr[cur + 1];
        T local_sum = 0;
        while (i_ptr < ref_end && j_ptr < cur_end) {
          int ref_col = csr_ind[i_ptr];
          int cur_col = csr_ind[j_ptr];
          if (ref_col == cur_col) {
            local_sum += weighted ? weight_j[ref_col] : static_cast<T>(1);
            i_ptr++;
            j_ptr++;
          } else if (ref_col < cur_col) {
            i_ptr++;
          } else {
            j_ptr++;
          }
        }
        weight_i[j] = local_sum;
      }
    }

    for (int j = 0; j < e; ++j) {
      T Wi = weight_i[j];
      T Ws = weight_s[j];
      weight_j[j] = (gamma * csr_val[j]) * (Wi / (Ws - Wi));
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time =
      std::chrono::duration_cast<std::chrono::nanoseconds>(end - start)
          .count();
  cout << "Average execution time of kernels: "
       << (time * 1e-9f) / iteration << " (s)\n";
}

void printMatrix(const matrix &M) {
  for (size_t i = 0; i < M.size(); i++) {
    for (size_t j = 0; j < M[i].size(); j++) cout << M[i][j] << " ";
    cout << endl;
  }
}

template <typename T>
void printVector(const vector<T> &V, const char *msg) {
  cout << msg << "[ ";
  for_each(V.begin(), V.end(), [](T a) { cout << a << " "; });
  cout << "]" << endl;
}

int main(int argc, char **argv) {
  if (argc != 4) {
    cout << "Usage: " << argv[0] << " <rows> <cols> <iteration>\n";
    return 1;
  }

  int numRow = atoi(argv[1]);
  int numCol = atoi(argv[2]);
  int iteration = atoi(argv[3]);
  srand(2);

  matrix M;
  vector<vtype> rowElems(numCol);
  for (int r = 0; r < numRow; r++) {
    for (int c = 0; c < numCol; c++) rowElems[c] = rand() % 10;
    M.push_back(rowElems);
  }

  int row = M.size();
  int col = M[0].size();
  printf("Number of matrix rows and cols: %d %d\n", row, col);
  vector<vtype> csr_val;
  vector<int> csr_ptr = {0};
  vector<int> csr_ind;
  int nnz = 0;

  for (int i = 0; i < row; i++) {
    for (int j = 0; j < col; j++) {
      if (M[i][j] != static_cast<vtype>(0)) {
        csr_val.push_back(M[i][j]);
        csr_ind.push_back(j);
        nnz++;
      }
    }
    csr_ptr.push_back(nnz);
  }

  if (row <= 16 && col <= 16) {
    printMatrix(M);
    printVector(csr_val, "values = ");
    printVector(csr_ptr, "row pointer = ");
    printVector(csr_ind, "col indices = ");
  }

  jaccard_weight<vtype>(iteration, row, nnz, csr_ptr.data(), csr_ind.data(),
                        csr_val.data(), true);
  jaccard_weight<vtype>(iteration, row, nnz, csr_ptr.data(), csr_ind.data(),
                        csr_val.data(), false);

  return 0;
}
