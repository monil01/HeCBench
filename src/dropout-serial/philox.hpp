#pragma once
#include <array>
#include <cstdint>

// Philox4x32-10 counter permutation, matching the original per-thread cuRAND
// subsequence and scalar-offset contract. No CUDA runtime is required.
class DropoutPhilox {
  std::array<uint32_t,4> counter_, output_;
  std::array<uint32_t,2> key_;
  unsigned lane_;
  std::array<uint32_t,4> block() const {
    auto c=counter_;auto k=key_;
    for(unsigned round=0;round<10;++round){
      const uint64_t a=uint64_t(0xd2511f53u)*c[0];
      const uint64_t b=uint64_t(0xcd9e8d57u)*c[2];
      c={uint32_t(b>>32)^c[1]^k[0],uint32_t(b),
         uint32_t(a>>32)^c[3]^k[1],uint32_t(a)};
      k[0]+=0x9e3779b9u;k[1]+=0xbb67ae85u;
    }
    return c;
  }
public:
  DropoutPhilox(uint64_t seed,uint64_t subsequence,uint64_t offset)
      : counter_{uint32_t(offset/4),uint32_t((offset/4)>>32),
                 uint32_t(subsequence),uint32_t(subsequence>>32)},
        key_{uint32_t(seed),uint32_t(seed>>32)},lane_(offset&3) {
    output_=block();
  }
  std::array<uint32_t,4> words() {
    const auto previous=output_;
    for(unsigned j=0;j<4;++j)if(++counter_[j])break;
    output_=block();
    std::array<uint32_t,4> result{};
    for(unsigned j=0;j<4;++j){unsigned k=lane_+j;result[j]=k<4?previous[k]:output_[k-4];}
    return result;
  }
  std::array<float,4> uniform4() {
    auto integers=words();std::array<float,4> result{};
    for(unsigned j=0;j<4;++j){
      // Conversion rounds to binary32 before the exact power-of-two scale.
      // The final half-unit addition permits 1.0f, as in curand_uniform4.
      const float converted=static_cast<float>(integers[j]);
      result[j]=converted*0x1p-32f+0x1p-33f;
    }
    return result;
  }
};
