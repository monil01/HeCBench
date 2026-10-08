#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

constexpr int row_size = 360;
constexpr int col_size = 640;
constexpr int max_iterations = 100;

struct ComplexF {
  float real;
  float imag;
};

struct MandelParameters {
  int row_count_;
  int col_count_;
  int max_iterations_;

  float scale_row(int i) const { return -1.5f + (i * (2.0f / row_count_)); }
  float scale_col(int i) const { return -1.0f + (i * (2.0f / col_count_)); }

  int point(const ComplexF& c) const {
    int count = 0;
    ComplexF z{0.0f, 0.0f};
    for (int i = 0; i < max_iterations_; ++i) {
      float r = z.real;
      float im = z.imag;
      if (((r * r) + (im * im)) >= 4.0f) break;
      z.real = r * r - im * im + c.real;
      z.imag = 2.0f * r * im + c.imag;
      count++;
    }
    return count;
  }
};

class Mandel {
 public:
  Mandel(int rows, int cols, int max_iterations)
      : params_{rows, cols, max_iterations}, data_(rows * cols) {}

  void evaluate() {
    for (int i = 0; i < params_.row_count_; ++i) {
      for (int j = 0; j < params_.col_count_; ++j) {
        data_[i * params_.col_count_ + j] =
            params_.point({params_.scale_row(i), params_.scale_col(j)});
      }
    }
  }

  double evaluate_timed() {
    auto start = std::chrono::steady_clock::now();
    evaluate();
    auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(end - start).count();
  }

  void print() const {
    if (params_.row_count_ > 128 || params_.col_count_ > 128) {
      std::cout << "No Print() output due to size too large" << std::endl;
      return;
    }
    for (int i = 0; i < params_.row_count_; ++i) {
      for (int j = 0; j < params_.col_count_; ++j) {
        std::cout << std::setw(1)
                  << ((data_[i * params_.col_count_ + j] >= params_.max_iterations_) ? "x" : " ");
      }
      std::cout << std::endl;
    }
  }

  void verify(const Mandel& other) const {
    if (other.params_.row_count_ != params_.row_count_ ||
        other.params_.col_count_ != params_.col_count_) {
      std::cout << "Fail verification - matrix size is different" << std::endl;
      throw std::runtime_error("Verification failure");
    }

    int diff = 0;
    for (size_t i = 0; i < data_.size(); ++i) {
      if (data_[i] != other.data_[i]) diff++;
    }
    double ratio = static_cast<double>(diff) / static_cast<double>(data_.size());
    if (ratio > 0.05) {
      std::cout << "Fail verification - diff larger than tolerance" << std::endl;
      throw std::runtime_error("Verification failure");
    }
  }

 private:
  MandelParameters params_;
  std::vector<int> data_;
};

static void usage(const char* program)
{
  std::cout << " Incorrect parameters\n";
  std::cout << " Usage: " << program << " <repeat>\n\n";
  std::exit(-1);
}

int main(int argc, char* argv[])
{
  if (argc != 2) usage(argv[0]);

  try {
    int repetitions = std::atoi(argv[1]);
    if (repetitions <= 0) throw std::runtime_error("invalid repetitions");

    Mandel parallel_ref(row_size, col_size, max_iterations);
    Mandel serial_ref(row_size, col_size, max_iterations);

    parallel_ref.evaluate();

    double kernel_time = 0.0;
    auto parallel_start = std::chrono::steady_clock::now();
    for (int i = 0; i < repetitions; ++i) {
      kernel_time += parallel_ref.evaluate_timed();
    }
    auto parallel_end = std::chrono::steady_clock::now();
    double parallel_time = std::chrono::duration<double>(parallel_end - parallel_start).count();

    parallel_ref.print();

    auto serial_start = std::chrono::steady_clock::now();
    serial_ref.evaluate();
    auto serial_end = std::chrono::steady_clock::now();
    double serial_time = std::chrono::duration<double>(serial_end - serial_start).count();

    std::cout << std::setw(20) << "Serial time: " << serial_time << " s\n";
    std::cout << std::setw(20) << "Average parallel time: "
              << (parallel_time / repetitions) * 1e3 << " ms\n";
    std::cout << std::setw(20) << "Average kernel execution time: "
              << (kernel_time / repetitions) * 1e3 << " ms\n";

    parallel_ref.verify(serial_ref);
  } catch (...) {
    std::cout << "Failure\n";
    std::terminate();
  }

  std::cout << "Success\n";
  return 0;
}
