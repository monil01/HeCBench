#pragma once
#include <cstdint>
#include <vector>

struct V2 { float x,y; };
struct V3 { float v[3]; };
struct V4 { float x,y,z,q; };
struct Mask { uint32_t imask; int excl; };
struct Cj4 { int cj[4]; Mask imei[2]; };
struct Sci { int sci,shift,start,end; };
struct Excl { uint32_t pair[32]; };
struct Data {
    std::vector<V4> xq;
    std::vector<V3> force,shift,shift_force;
    std::vector<Cj4> cj4;
    std::vector<Sci> sci;
    std::vector<Excl> excl;
    std::vector<int> types;
    std::vector<V2> nbfp;
    int blocks = 3199, num_types = 32;
    float cutoff2 = 1.f, beta = 3.12341f, eps = 138.935f;
};
constexpr int num_atoms = (3199*8+8)*8+8;
constexpr int central_shift = 22;
constexpr float min_distance2 = 3.82e-7f;
float pme_correction(float z2);
void kernel(Data& data, bool calc_shift);
void initialize_standard(Data& data);
bool verify_standard(const Data& data);
