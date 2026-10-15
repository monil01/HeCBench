#include "sobel.h"
#include "kernels.cpp"
#include <climits>
// Whole original OMP pixel loop; source AMD notice in kernels.cpp/main.cpp.
void sobel_filter(const uchar4* inputImageData,uchar4* outputImageData,uint width,uint height){
  if(!inputImageData||!outputImageData||!width||!height||width>16384||height>16384){std::fprintf(stderr,"Invalid Sobel geometry\n");std::exit(1);}
      for (uint y = 1; y < height - 1; y++)
        for (uint x = 1; x < width - 1; x++) 
        {
          int c = x + y * width;
          float4 i00 = convert_float4(inputImageData[c - 1 - width]);
          float4 i01 = convert_float4(inputImageData[c - width]);
          float4 i02 = convert_float4(inputImageData[c + 1 - width]);

          float4 i10 = convert_float4(inputImageData[c - 1]);
          float4 i12 = convert_float4(inputImageData[c + 1]);

          float4 i20 = convert_float4(inputImageData[c - 1 + width]);
          float4 i21 = convert_float4(inputImageData[c + width]);
          float4 i22 = convert_float4(inputImageData[c + 1 + width]);

          const float4 two = {2.f, 2.f, 2.f, 2.f};

          float4 Gx = i00 + two * i10 + i20 - i02  - two * i12 - i22;

          float4 Gy = i00 - i20  + two * i01 - two * i21 + i02  -  i22;

          /* taking root of sums of squares of Gx and Gy */
          outputImageData[c] = convert_uchar4({sqrtf(Gx.x*Gx.x + Gy.x*Gy.x)/2.f,
                                               sqrtf(Gx.y*Gx.y + Gy.y*Gy.y)/2.f,
                                               sqrtf(Gx.z*Gx.z + Gy.z*Gy.z)/2.f,
                                               sqrtf(Gx.w*Gx.w + Gy.w*Gy.w)/2.f});
      }
}
