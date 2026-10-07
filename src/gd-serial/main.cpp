#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

struct Classification_Data_CRS {
  long nzmax;
  int m;
  int n;
  std::vector<float> values;
  std::vector<int> col_index;
  std::vector<int> row_ptr;
  std::vector<int> y_label;
};

static void split(std::vector<std::string> &tokens, const std::string &s,
                  char delimiter) {
  tokens.clear();
  std::string token;
  std::istringstream tokenStream(s);
  while (std::getline(tokenStream, token, delimiter)) {
    tokens.push_back(token);
  }
}

static void get_CRSM_from_svm(Classification_Data_CRS &M,
                              const std::string &file_path) {
  std::ifstream libsvm_file(file_path);
  if (!libsvm_file.is_open()) {
    std::cout << "Could not find the SMV file, check again!" << std::endl;
    std::exit(1);
  }

  std::cout << "Processing the SVM file" << std::endl;
  std::vector<std::string> tokens;
  M.row_ptr.push_back(0);
  M.n = 0;

  std::string observation;
  while (std::getline(libsvm_file, observation)) {
    std::istringstream iss_obs(observation);
    std::vector<std::string> fields(std::istream_iterator<std::string>{iss_obs},
                                    std::istream_iterator<std::string>());
    if (fields.empty()) continue;

    M.y_label.push_back(std::stoi(fields[0]));
    for (std::vector<std::string>::iterator iter = fields.begin() + 1;
         iter != fields.end(); ++iter) {
      split(tokens, *iter, ':');
      int col = std::stoi(tokens[0]);
      M.col_index.push_back(col - 1);
      M.values.push_back(std::stof(tokens[1]));
      if (M.n < col) M.n = col;
    }
    M.row_ptr.push_back((int)M.col_index.size());
  }

  M.m = (int)M.row_ptr.size() - 1;
  M.nzmax = (long)M.values.size();

  for (int i = 0; i < M.m; i++) {
    double norm_sqrd = 0.0;
    for (int j = M.row_ptr[i]; j < M.row_ptr[i + 1]; j++) {
      assert((size_t)j < M.values.size());
      norm_sqrd += std::pow(M.values[j], 2);
    }
    double norm = std::sqrt(norm_sqrd);
    if (norm == 0.0) continue;
    for (int j = M.row_ptr[i]; j < M.row_ptr[i + 1]; j++) {
      M.values[j] = (float)(M.values[j] / norm);
    }
  }

  std::cout << "Finished processing the LIBSVM file. " << M.m
            << " observations and " << M.n
            << " features were read. The total number of non-zero elements are: "
            << M.nzmax << std::endl;
}

static void compute_serial(const std::vector<float> &x, std::vector<float> &grad,
                           const Classification_Data_CRS &A,
                           float &total_obj_val, int &correct) {
  for (int i = 0; i < A.m; i++) {
    float xp = 0.0f;
    for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++) {
      xp += A.values[j] * x[A.col_index[j]];
    }

    total_obj_val += std::log(1.0f + std::exp(-xp * A.y_label[i]));

    float prediction = 1.0f / (1.0f + std::exp(-xp));
    int t = (prediction >= 0.5f) ? 1 : -1;
    if (A.y_label[i] == t) correct++;

    float accum = std::exp(-A.y_label[i] * xp);
    accum = accum / (1.0f + accum);
    for (int j = A.row_ptr[i]; j < A.row_ptr[i + 1]; j++) {
      grad[A.col_index[j]] += -accum * A.values[j] * A.y_label[i];
    }
  }
}

static void reference_train(const Classification_Data_CRS &A, int iters,
                            float alpha, float lambda, float &obj_val,
                            float &train_error) {
  std::vector<float> x(A.n, 0.0f);
  std::vector<float> grad(A.n, 0.0f);

  for (int k = 0; k < iters; k++) {
    std::fill(grad.begin(), grad.end(), 0.0f);
    float total_obj_val = 0.0f;
    int correct = 0;
    compute_serial(x, grad, A, total_obj_val, correct);

    float l2_norm = 0.0f;
    for (int i = 0; i < A.n; i++) l2_norm += x[i] * x[i];
    obj_val = total_obj_val / (float)A.m + 0.5f * lambda * l2_norm;
    train_error = 1.0f - (correct / (float)A.m);

    for (int i = 0; i < A.n; i++) {
      float g = grad[i] / (float)A.m + lambda * x[i];
      x[i] = x[i] - alpha * g;
    }
  }
}

int main(int argc, const char *argv[]) {
  if (argc != 5) {
    std::printf("Usage: %s <path to file> <lambda> <alpha> <repeat>\n", argv[0]);
    return 1;
  }

  const std::string file_path = argv[1];
  const float lambda = (float)std::atof(argv[2]);
  const float alpha = (float)std::atof(argv[3]);
  const int iters = std::atoi(argv[4]);

  Classification_Data_CRS A;
  get_CRSM_from_svm(A, file_path);

  std::vector<float> x(A.n, 0.0f);
  std::vector<float> grad(A.n, 0.0f);

  float obj_val = 0.0f;
  float train_error = 0.0f;

  auto start = std::chrono::steady_clock::now();
  for (int k = 0; k < iters; k++) {
    std::fill(grad.begin(), grad.end(), 0.0f);
    float total_obj_val = 0.0f;
    int correct = 0;
    compute_serial(x, grad, A, total_obj_val, correct);

    float l2_norm = 0.0f;
    for (int i = 0; i < A.n; i++) {
      l2_norm += x[i] * x[i];
    }

    obj_val = total_obj_val / (float)A.m + 0.5f * lambda * l2_norm;
    train_error = 1.0f - (correct / (float)A.m);

    for (int i = 0; i < A.n; i++) {
      float g = grad[i] / (float)A.m + lambda * x[i];
      x[i] = x[i] - alpha * g;
    }
  }
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::printf("Training time takes %lf (s) for %d iterations\n\n",
              time * 1e-9, iters);
  std::printf("object value = %f train_error = %f\n", obj_val, train_error);

  float ref_obj = 0.0f;
  float ref_error = 0.0f;
  reference_train(A, iters, alpha, lambda, ref_obj, ref_error);

  const float atol = 1e-4f;
  const float rtol = 1e-3f;
  float obj_diff = std::fabs(obj_val - ref_obj);
  float obj_bound = atol + rtol * std::fabs(ref_obj);
  float err_diff = std::fabs(train_error - ref_error);
  float err_bound = atol + rtol * std::fabs(ref_error);

  std::printf("Objective value : serial = %f, reference = %f, |diff| = %e (bound %e)\n",
              obj_val, ref_obj, obj_diff, obj_bound);
  std::printf("Training error  : serial = %f, reference = %f, |diff| = %e (bound %e)\n",
              train_error, ref_error, err_diff, err_bound);

  bool ok = (obj_diff <= obj_bound) && (err_diff <= err_bound);
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
