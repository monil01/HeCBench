#pragma once
#include <cstdint>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <algorithm>

using uint = unsigned int;
using ushort = unsigned short;
using ulong = unsigned long;
// Plain scalar records for the original input/output layouts.
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct double2 { double x, y; };
struct uint2 { uint x, y; };
struct uint3 { uint x, y, z; };
struct uint4 { uint x, y, z, w; };
struct int2 { int x, y; };
inline float2 make_float2(float x, float y) { return {x,y}; }
inline float3 make_float3(float x, float y, float z) { return {x,y,z}; }
inline double2 make_double2(double x, double y) { return {x,y}; }
inline uint2 make_uint2(uint x, uint y) { return {x,y}; }
inline void *checked_allocate(size_t n) {
    void *p = std::calloc(1, n);
    if (!p) { std::fprintf(stderr, "Allocation failed (%zu bytes)\n", n); std::exit(1); }
    return p;
}
#define host_allocate(p, n) ((p) = static_cast<decltype((p)+0)>(checked_allocate(n)))
inline float bits_float(uint bits) { float f; std::memcpy(&f, &bits, 4); return f; }
inline uint float_bits(float f) { uint bits; std::memcpy(&bits, &f, 4); return bits; }

