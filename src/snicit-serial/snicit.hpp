// Scalar port of IDEA@CUHK SNICIT (MIT); see LICENSE and README.
#pragma once
#include <string>
#include <vector>

namespace snicit {
struct Layer {
    int n=0, k=0;
    std::vector<float> weight, bias;
    std::vector<int> offsets, columns;
    std::vector<float> values;
};
struct Model {
    int neurons=0, layers=0, threshold=0, input_size=0;
    bool cifar=false;
    Layer input, output;
    std::vector<Layer> hidden;
};
struct Data { std::vector<float> input; std::vector<int> labels; };
struct Timing { double sparse_us=0, post_us=0; };
Model load_model(const std::string& root, const std::string& benchmark, int threshold);
Data load_data(const std::string& root, const Model& model, int count);
float clip(float value);
void dense(const std::vector<float>& input, const Layer& layer, int rows,
           bool clipping, std::vector<float>& output);
void sparse(const std::vector<float>& input, const Layer& layer,
            const std::vector<int>& rows, bool with_bias, bool clipping,
            std::vector<float>& output);
std::vector<int> seeds(const std::vector<float>& input, int rows, int neurons);
std::vector<int> cluster(std::vector<float>& input, int rows, int neurons,
                         const std::vector<int>& centers, std::vector<int>& lut);
std::vector<int> update(std::vector<float>& delta, const std::vector<float>& product,
                        const Layer& layer, const std::vector<int>& active,
                        const std::vector<int>& lut);
void recover(std::vector<float>& delta, int neurons, const std::vector<int>& lut);
int prediction(const float* logits, int classes=10);
std::vector<float> run_batch(const Model& model, const std::vector<float>& input,
                            int rows, int round, Timing& timing,
                            const std::string& trace_directory);
}
