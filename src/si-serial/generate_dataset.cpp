// Serial translation of si-cuda/src/generate_dataset.cpp (GPL-3.0).
// The Zipf sampling formula is derived from Lucas Lersch's MIT-licensed
// cpp_random_distributions at 6ae38ecf5dbeb1150b80ecf051cb43cb88ba697a.
// See ZIPF-LICENSE for that formula's license.
#include "common.hpp"
#include <cmath>
#include <iostream>
#include <random>

static double zeta(unsigned int n, double theta) {
    double result = 0;
    for (size_t i = 1; i <= n; ++i) result += std::pow(1.0 / i, theta);
    return result;
}

int main(int argc, char** argv) {
    try {
        std::string output = "out", distribution = "uniform";
        unsigned int iterations = 10000000, universe = 0, cardinality = 100;
        double prob = 0.5, stdev = 2.0, skew = 0.9;
        bool haveUniverse = false;
        for (int i = 1; i < argc; ++i) {
            std::string name = argv[i];
            if (name == "--help") {
                std::cout << "--distribution {uniform|normal|bernoulli|zipf} (uniform)\n"
                             "--output PREFIX (out) --iterations N (10000000)\n"
                             "--universe N --k N, -k N (100)\n"
                             "--prob P (0.5) --stdev S (2.0) --skew T (0.9)\n";
                return 0;
            }
            // The original Makefile uses -k although cxxopts declares k.
            if (name.size() > 2 && name.substr(0, 2) == "-k" && name[2] != '=')
                name = "--k=" + name.substr(2);
            std::string value = optionValue(i, argc, argv, name);
            if (name == "--output") output = value;
            else if (name == "--distribution") distribution = value;
            else if (name == "--iterations") iterations = unsignedOption(value);
            else if (name == "--universe") { universe = unsignedOption(value); haveUniverse = true; }
            else if (name == "--k" || name == "-k") cardinality = unsignedOption(value);
            else if (name == "--prob" || name == "--stdev" || name == "--skew") {
                size_t pos = 0;
                double x = std::stod(value, &pos);
                if (pos != value.size() || !std::isfinite(x)) throw std::runtime_error("Invalid real: " + value);
                if (name == "--prob") prob = x;
                if (name == "--stdev") stdev = x;
                if (name == "--skew") skew = x;
            } else throw std::runtime_error("Unknown option: " + name);
        }
        if (!haveUniverse) {
            std::cout << "No universe given! Exiting...\n";
            return 1;
        }
        if (!universe || universe > static_cast<unsigned int>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Universe must be positive and fit the original int sampler");
        if (distribution != "uniform" && distribution != "normal" &&
            distribution != "bernoulli" && distribution != "zipf")
            throw std::runtime_error("Unknown distribution: " + distribution);
        if (prob < 0 || prob > 1 || stdev <= 0 || skew <= 0 || skew >= 1)
            throw std::runtime_error("Invalid distribution parameter");
        std::string suffix = distribution + "_" + std::to_string(cardinality) + "_" + std::to_string(universe);
        if (distribution == "uniform") suffix += "_" + std::to_string(iterations);
        else if (distribution == "normal") suffix += "_" + std::to_string(iterations) + "_" + std::to_string(stdev);
        else if (distribution == "bernoulli") suffix += "_" + std::to_string(prob);
        else suffix += "_" + std::to_string(iterations) + "_" + std::to_string(skew);
        suffix += ".bin";
        double z = 0, z2 = 0;
        if (distribution == "zipf") { z = zeta(universe, skew); z2 = zeta(2, skew); }
        std::vector<std::vector<unsigned int>> sets;
        sets.reserve(cardinality);
        for (size_t i = 0; i < cardinality; ++i) {
            // Preserve the original re-seeding for EVERY set: all generated
            // sets are identical, including in the standard benchmark run.
            std::mt19937_64 gen(19937);
            std::vector<unsigned char> bits(universe, 0);
            std::uniform_int_distribution<> uniform(1, universe);
            std::normal_distribution<> normal(universe / 2, stdev);
            std::bernoulli_distribution bernoulli(prob);
            if (distribution == "bernoulli") {
                for (size_t k = 0; k < universe; ++k) if (bernoulli(gen)) bits[k] = 1;
            } else {
                for (size_t k = 0; k < iterations; ++k) {
                    double index;
                    if (distribution == "uniform") index = std::round(uniform(gen));
                    else if (distribution == "normal") index = std::round(normal(gen));
                    else {
                        double alpha = 1 / (1 - skew);
                        double eta = (1 - std::pow(2.0 / universe, 1 - skew)) / (1 - z2 / z);
                        double u = std::generate_canonical<double, std::numeric_limits<double>::digits>(gen);
                        double uz = u * z;
                        if (uz < 1.0) index = 1;
                        else if (uz < 1.0 + std::pow(0.5, skew)) index = 2;
                        else index = static_cast<unsigned int>(1 + universe * std::pow(eta * u - eta + 1, alpha));
                    }
                    // Original boost::dynamic_bitset::set asserts for these
                    // draws. Reject explicitly; do not silently clamp/resample.
                    if (!std::isfinite(index) || index < 0 || index >= universe)
                        throw std::runtime_error("Original generator draw outside bitset; cannot generate this dataset faithfully");
                    bits[static_cast<size_t>(index)] = 1;
                }
            }
            std::vector<unsigned int> set;
            for (size_t k = 0; k < bits.size(); ++k) if (bits[k]) set.push_back(k + 1);
            sets.push_back(std::move(set));
        }
        std::cout << "Sorting sets in ascending order\n";
        std::sort(sets.begin(), sets.end(), [](const std::vector<unsigned int>& a, const std::vector<unsigned int>& b) { return a.size() < b.size(); });
        std::string path = output + "_asc_" + suffix;
        std::cout << "Writing dataset to " << path << '\n';
        writeDataset(sets, universe, path);
        std::cout << "Sorting sets in descending order\n";
        std::sort(sets.begin(), sets.end(), [](const std::vector<unsigned int>& a, const std::vector<unsigned int>& b) { return a.size() > b.size(); });
        path = output + "_desc_" + suffix;
        std::cout << "Writing dataset to " << path << '\n';
        writeDataset(sets, universe, path);
        std::cout << "Finished!\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
