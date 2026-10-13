// Input order and rand() contract derived from Intel crossEntropy; see NOTICE.
#include "problem.h"
#include "half.h"
#include <cstdlib>

std::size_t positions(const Problem &p) { return std::size_t(p.batch) * p.height; }
std::size_t predictions(const Problem &p) { return positions(p) * p.width; }
static double random_value() { return std::rand() / double(RAND_MAX); }

void initialize(Problem &p)
{
    const auto n = predictions(p), m = positions(p);
    if (p.precision == FP16) {
        p.hp.resize(n); p.hg.resize(m); p.hn.resize(m); p.hw.resize(m);
        for (auto &x : p.hp) x = half_from_double(random_value());
        for (auto &x : p.hg) x = half_from_double(random_value());
        for (auto &x : p.hn) x = half_from_double(random_value());
        for (auto &x : p.hw) x = half_from_double(random_value());
    } else if (p.precision == FP32) {
        p.fp.resize(n); p.fg.resize(m); p.fn.resize(m); p.fw.resize(m);
        for (auto &x : p.fp) x = static_cast<float>(random_value());
        for (auto &x : p.fg) x = static_cast<float>(random_value());
        for (auto &x : p.fn) x = static_cast<float>(random_value());
        for (auto &x : p.fw) x = static_cast<float>(random_value());
    } else {
        p.dp.resize(n); p.dg.resize(m); p.dn.resize(m); p.dw.resize(m);
        for (auto &x : p.dp) x = random_value();
        for (auto &x : p.dg) x = random_value();
        for (auto &x : p.dn) x = random_value();
        for (auto &x : p.dw) x = random_value();
    }
    p.target.resize(m); p.mask.resize(m);
    // These preserve the actual source macro rand() % (b-a) + a, not its comment.
    for (auto &x : p.target) x = std::rand() % (p.width - 1);
    for (auto &x : p.mask) x = std::rand() % 1;
}

void allocate_output(const Problem &p, Output &output)
{
    if (p.precision == FP16) output.half.resize(predictions(p));
    else if (p.precision == FP32) output.single.resize(predictions(p));
    else output.real.resize(predictions(p));
}
