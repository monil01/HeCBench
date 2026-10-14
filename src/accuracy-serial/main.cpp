#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include <random>
#include <algorithm>
#include <vector>

// Independent oracle: select the top-K (value, original column) records.
// The source ranks tied values by increasing column, including the label.
static int selected_labels(int rows, int cols, int k,
                           const float* data, const int* labels) {
  std::vector<int> columns(cols);
  int hits = 0;
  for (int row = 0; row < rows; ++row) {
    for (int col = 0; col < cols; ++col) columns[col] = col;
    auto earlier = [&](int left, int right) {
      const float a = data[(size_t)row * cols + left];
      const float b = data[(size_t)row * cols + right];
      return a > b || (a == b && left < right);
    };
    const int selected = std::min(k, cols);
    if (selected < cols)
      std::nth_element(columns.begin(), columns.begin() + selected,
                       columns.end(), earlier);
    hits += std::find(columns.begin(), columns.begin() + selected,
                      labels[row]) != columns.begin() + selected;
  }
  return hits;
}
#include "reference.h"

int main(int argc, char* argv[])
{
  if (argc != 5) {
    printf("Usage: %s <number of rows> <number of columns> <top K> <repeat>\n", argv[0]);
    return 1;
  }
  const int nrows = atoi(argv[1]);
  const int ndims = atoi(argv[2]);
  const int top_k = atoi(argv[3]);
  const int repeat = atoi(argv[4]);
  if (nrows < 4 || ndims <= 0 || top_k < 0 || repeat <= 0 ||
      (size_t)nrows * ndims > 2147483647u) return 1;

  const int data_size = nrows * ndims;

  const int label_size_bytes = nrows * sizeof(int);
  const size_t data_size_bytes = data_size * sizeof(float);

  int *label = (int*) malloc (label_size_bytes);

  srand(123);
  for (int i = 0; i < nrows; i++)
    label[i] = rand() % ndims;

  float *data = (float*) malloc (data_size_bytes);

  std::default_random_engine g (123);
  std::uniform_real_distribution<float> distr (0.f, 1.f);
  for (int i = 0; i < data_size; i++) {
    data[i] = distr(g);
  }

  int count_ref = reference(nrows, ndims, top_k, data, label);
  const int independently_selected = selected_labels(nrows, ndims, top_k, data, label);
  if (independently_selected != count_ref) {
    fprintf(stderr, "FAIL independent top-K selection oracle\n");
    free(label);
    free(data);
    return 1;
  }

  int count[1];
  bool all_ok = true;

  for (int ngrid = nrows / 4; ngrid <= nrows; ngrid += nrows / 4) {

    printf("Grid size is %d\n", ngrid);

    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      count[0] = 0;

      for (int row = 0; row < nrows; row++) {
        const int label_data = label[row];
        const float label_pred = data[row * ndims + label_data];
        int ngt = 0;
        for (int col = 0; col < ndims; col++) {
          const float pred = data[row * ndims + col];
          if (pred > label_pred || (pred == label_pred && col <= label_data)) {
            ++ngt;
          }
        }
        if (ngt <= top_k) {
          ++count[0];
        }
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of accuracy kernel: %f (us)\n", (time * 1e-3f) / repeat);

    bool ok = (count[0] == count_ref);
    all_ok = all_ok && ok;
    printf("%s\n", ok ? "PASS" : "FAIL");
  }

  free(label);
  free(data);

  return all_ok ? 0 : 1;
}
