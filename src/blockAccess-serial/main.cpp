#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static void convert(const std::vector<float>& input,
                    std::vector<unsigned char>& output)
{
    for (size_t i = 0; i < input.size(); ++i)
        output[i] = static_cast<unsigned char>(static_cast<int>(input[i]));
}

int main(int argc, char* argv[])
{
    if (argc != 4) {
        std::printf("Block access N elements where N is represented as rows x columns\n");
        std::printf("Usage: %s <number of rows> <number of columns> <repeat>\n", argv[0]);
        return 1;
    }

    const int nrows = std::atoi(argv[1]);
    const int ncols = std::atoi(argv[2]);
    const int repeat = std::atoi(argv[3]);
    if (nrows < 0 || ncols < 0 || repeat <= 0)
        return 1;

    const size_t requested = static_cast<size_t>(nrows) * static_cast<size_t>(ncols);
    const size_t n = (requested + 3) / 4 * 4;

    std::vector<float> input(n);
    std::vector<unsigned char> output(n);
    std::vector<unsigned char> reference(n);

    std::mt19937 gen{19937};
    std::normal_distribution<float> distribution{-128.0f, 127.0f};
    for (float& value : input)
        value = distribution(gen);

    convert(input, reference);
    convert(input, output);

    bool error = false;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char expected = static_cast<unsigned char>(static_cast<int>(input[i]));
        if (output[i] != expected) {
            std::printf("@%zu: out[%u] != %u\n", i, output[i], expected);
            error = true;
            break;
        }
        if (reference[i] != expected) {
            std::printf("@%zu: out_ref[%u] != %u\n", i, reference[i], expected);
            error = true;
            break;
        }
    }
    std::printf("%s\n", error ? "FAIL" : "PASS");
    if (error)
        return 1;

    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
        convert(input, reference);
    auto end = std::chrono::steady_clock::now();
    const auto reference_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::printf("Average execution time of the reference kernel: %f (us)\n",
                (reference_ns * 1e-3) / repeat);

    start = std::chrono::steady_clock::now();
    for (int i = 0; i < repeat; ++i)
        convert(input, output);
    end = std::chrono::steady_clock::now();
    const auto block_ns =
        std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::printf("Average execution time of the blockAccess kernel: %f (us)\n",
                (block_ns * 1e-3) / repeat);
    return 0;
}
