
#define CLAMP_TO_EDGE 
#define MAC

#include <stdio.h>
#include <stdlib.h>
#include <memory>
#include <iostream>
#include <cassert>
#include <chrono>
#include <cerrno>
#include <climits>
#include <fstream>
#include <string>
#include <vector>

#include "main.h"
#include "shrUtils.h"

typedef struct { float x; float y; float z; float w; } float4 ;


inline float4 operator*(float4 a, float4 b)
{
    return {a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w};
}

inline float4 operator*(float4 a, float b)
{
    return {a.x * b, a.y * b, a.z * b,  a.w * b};
}

inline float4 operator+(float4 a, float4 b)
{
    return {a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w};
}

inline float4 operator-(float4 a, float4 b)
{
    return {a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w};
}
// Inline device function to convert 32-bit unsigned integer to floating point rgba color 
//*****************************************************************
float4 rgbaUintToFloat4(const unsigned int uiPackedRGBA)
{
    float4 rgba;
    rgba.x = uiPackedRGBA & 0xff;
    rgba.y = (uiPackedRGBA >> 8) & 0xff;
    rgba.z = (uiPackedRGBA >> 16) & 0xff;
    rgba.w = (uiPackedRGBA >> 24) & 0xff;
    return rgba;
}

// Inline device function to convert floating point rgba color to 32-bit unsigned integer
//*****************************************************************
unsigned int rgbaFloat4ToUint(float4 rgba)
{
    // The authoritative source CPU conversion clamps negative values to zero.
    if (rgba.x < 0.0f) rgba.x = 0.0f;
    if (rgba.y < 0.0f) rgba.y = 0.0f;
    if (rgba.z < 0.0f) rgba.z = 0.0f;
    if (rgba.w < 0.0f) rgba.w = 0.0f;
    unsigned int uiPackedRGBA = 0U;
    uiPackedRGBA |= 0x000000FF & (unsigned int)rgba.x;
    uiPackedRGBA |= 0x0000FF00 & (((unsigned int)rgba.y) << 8);
    uiPackedRGBA |= 0x00FF0000 & (((unsigned int)rgba.z) << 16);
    uiPackedRGBA |= 0xFF000000 & (((unsigned int)rgba.w) << 24);
    return uiPackedRGBA;
}

// Transpose kernel (see transpose SDK sample for details)
//*****************************************************************
void Transpose(const unsigned int* uiDataIn, 
               unsigned int* uiDataOut, 
               const size_t iWidth, const size_t iHeight)
{
  // All 256 logical tile loads complete before any transposed store.
  for (size_t ty = 0; ty < iHeight; ty += 16)
    for (size_t tx = 0; tx < iWidth; tx += 16) {
      unsigned int tile[16 * 17];
      for (size_t ly = 0; ly < 16; ++ly)
        for (size_t lx = 0; lx < 16; ++lx)
          if (tx + lx < iWidth && ty + ly < iHeight)
            tile[ly * 17 + lx] = uiDataIn[(ty + ly) * iWidth + tx + lx];
      for (size_t ly = 0; ly < 16; ++ly)
        for (size_t lx = 0; lx < 16; ++lx)
          if (ty + lx < iHeight && tx + ly < iWidth)
            uiDataOut[(tx + ly) * iHeight + ty + lx] = tile[lx * 17 + ly];
    }
}

void SimpleRecursiveRGBA(
  const unsigned int* uiDataIn,
  unsigned int* uiDataOut,
  const size_t iWidth, const size_t iHeight, const float a)
{

  const unsigned int* baseIn = uiDataIn;
  unsigned int* baseOut = uiDataOut;
  for (size_t X = 0; X < iWidth; X++) {
    // advance global pointers to correct column for this work item and x position
    uiDataIn = baseIn + X;    
    uiDataOut = baseOut + X;

    // start forward filter pass
    float4 yp = rgbaUintToFloat4(*uiDataIn);  // previous output
    for (size_t Y = 0; Y < iHeight; Y++) 
    {
      float4 xc = rgbaUintToFloat4(*uiDataIn);
      float4 yc = xc + (yp - xc) * a;
      *uiDataOut = rgbaFloat4ToUint(yc);
      yp = yc;
      if (Y + 1 < iHeight) uiDataIn += iWidth;     // move to next row
      if (Y + 1 < iHeight) uiDataOut += iWidth;    // move to next row
    }

    // reset global pointers to point to last element in column for this work item and x position
    // Forward pass already ends at the last row.

    // start reverse filter pass: ensures response is symmetrical
    yp = rgbaUintToFloat4(*uiDataIn);
    for (int Y = static_cast<int>(iHeight) - 1; Y > -1; Y--) 
    {
      float4 xc = rgbaUintToFloat4(*uiDataIn);
      float4 yc = xc + (yp - xc) * a;
      *uiDataOut = rgbaFloat4ToUint((rgbaUintToFloat4(*uiDataOut) + yc) * 0.5f);
      yp = yc;
      if (Y > 0) uiDataIn -= iWidth;   // move to previous row
      if (Y > 0) uiDataOut -= iWidth;  // move to previous row
    }
  }
}

// Recursive Gaussian filter 
//*****************************************************************
//  parameters:	
//      uiDataIn - pointer to input data (RGBA image packed into 32-bit integers)
//      uiDataOut - pointer to output data 
//      iWidth  - image width
//      iHeight  - image height
//      a0-a3, b1, b2, coefp, coefn - filter parameters
//
//      If used, CLAMP_TO_EDGE is passed in via OpenCL clBuildProgram call options string at app runtime
//*****************************************************************
void RecursiveRGBA(const unsigned int* uiDataIn, 
                   unsigned int* uiDataOut, 
                   const size_t iWidth, const size_t iHeight, 
                   const float a0, const float a1, 
                   const float a2, const float a3, 
                   const float b1, const float b2, 
                   const float coefp, const float coefn)
{
    // compute X pixel location and check in-bounds
    //unsigned int X = mul24(get_group_id(0), get_local_size(0)) + get_local_id(0);

  const unsigned int* baseIn = uiDataIn;
  unsigned int* baseOut = uiDataOut;
  for (size_t X = 0; X < iWidth; X++) {

    // advance global pointers to correct column for this work item and x position
    uiDataIn = baseIn + X;    
    uiDataOut = baseOut + X;

    // start forward filter pass
    float4 xp = {0.0f,0.0f,0.0f,0.0f};  // previous input
    float4 yp = {0.0f,0.0f,0.0f,0.0f};  // previous output
    float4 yb = {0.0f,0.0f,0.0f,0.0f};  // previous output by 2

#ifdef CLAMP_TO_EDGE
    xp = rgbaUintToFloat4(*uiDataIn); 
    yb = xp * coefp;
    yp = yb;
#endif

    for (size_t Y = 0; Y < iHeight; Y++) 
    {
        float4 xc = rgbaUintToFloat4(*uiDataIn);
        float4 yc = (xc * a0) + (xp * a1) - (yp * b1) - (yb * b2);
		*uiDataOut = rgbaFloat4ToUint(yc);
        xp = xc; 
        yb = yp; 
        yp = yc; 
        if (Y + 1 < iHeight) uiDataIn += iWidth;     // move to next row
        if (Y + 1 < iHeight) uiDataOut += iWidth;    // move to next row
    }

    // reset global pointers to point to last element in column for this work item and x position
    // Forward pass already ends at the last row.

    // start reverse filter pass: ensures response is symmetrical
    float4 xn = {0.0f,0.0f,0.0f,0.0f};
    float4 xa = {0.0f,0.0f,0.0f,0.0f};
    float4 yn = {0.0f,0.0f,0.0f,0.0f};
    float4 ya = {0.0f,0.0f,0.0f,0.0f};

#ifdef CLAMP_TO_EDGE
    xn = rgbaUintToFloat4(*uiDataIn);
    xa = xn; 
    yn = xn * coefn;
    ya = yn;
#endif

    for (int Y = static_cast<int>(iHeight) - 1; Y > -1; Y--) 
    {
        float4 xc = rgbaUintToFloat4(*uiDataIn);
        float4 yc = (xn * a2) + (xa * a3) - (yn * b1) - (ya * b2);
        xa = xn; 
        xn = xc; 
        ya = yn; 
        yn = yc;
        *uiDataOut = rgbaFloat4ToUint(rgbaUintToFloat4(*uiDataOut) + yc);
        if (Y > 0) uiDataIn -= iWidth;   // move to previous row
        if (Y > 0) uiDataOut -= iWidth;  // move to previous row
    }
  }
}

double GPUGaussianFilterRGBA(const unsigned int* uiInput,
                             unsigned int* uiTmp,
                             unsigned int* uiOutput,
                             const unsigned int uiImageWidth,
                             const unsigned int uiImageHeight, 
                             const GaussParms* pGP)
{
#if USE_SIMPLE_FILTER
  float ema = pGP->ema;
#else
  float a0 = pGP->a0;
  float a1 = pGP->a1;
  float a2 = pGP->a2;
  float a3 = pGP->a3;
  float b1 = pGP->b1;
  float b2 = pGP->b2;
  float coefp = pGP->coefp;
  float coefn = pGP->coefn;
#endif


  auto start = std::chrono::steady_clock::now();

#if USE_SIMPLE_FILTER
  SimpleRecursiveRGBA(uiInput, uiTmp, uiImageWidth, uiImageHeight, ema);
#else
        RecursiveRGBA(uiInput, uiTmp, uiImageWidth, uiImageHeight, 
                    a0, a1, a2, a3, b1, b2, coefp, coefn);
#endif

  Transpose(uiTmp, uiOutput, uiImageWidth, uiImageHeight);
    
  // Reset Gaussian global work dimensions and variable args, then process in 2nd dimension
  // note width and height parameters flipped due to transpose

#if USE_SIMPLE_FILTER
  SimpleRecursiveRGBA(uiOutput, uiTmp, uiImageHeight, uiImageWidth, ema);
#else
        RecursiveRGBA(uiOutput, uiTmp, uiImageHeight, uiImageWidth, 
                    a0, a1, a2, a3, b1, b2, coefp, coefn);
#endif

  // Reset transpose global work dimensions and variable args 
  // note width and height parameters flipped due to 1st transpose
  // Launch transpose kernel in 2nd direction
  Transpose(uiTmp, uiOutput, uiImageHeight, uiImageWidth);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  return time;
}

// Same P6 RGB bytes and zero alpha as the original helper; bounded error paths.
static bool LoadImage(const char* path, unsigned char** out,
                      unsigned int* width, unsigned int* height) {
  std::ifstream f(path, std::ios::binary);
  auto token = [&f](std::string& v) {
    v.clear(); char c;
    while (f.get(c)) {
      if (c == '#') { f.ignore(4096, '\n'); continue; }
      if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
      v += c; break;
    }
    if (v.empty()) return false;
    while (f.get(c)) {
      if (c == ' ' || c == '\n' || c == '\r' || c == '\t') return true;
      if (v.size() >= 32) return false;
      v += c;
    }
    return false;
  };
  std::string v;
  if (!token(v) || v != "P6") return false;
  unsigned long d[3];
  for (int i = 0; i < 3; ++i) {
    if (!token(v) || v.find_first_not_of("0123456789") != std::string::npos) return false;
    errno = 0; char* end;
    d[i] = strtoul(v.c_str(), &end, 10);
    if (errno || *end) return false;
  }
  if (!d[0] || !d[1] || d[0] > 1920 || d[1] > 1080 || d[2] != 255) return false;
  const size_t count = d[0] * d[1];
  std::vector<unsigned char> rgb(count * 3);
  if (!f.read(reinterpret_cast<char*>(rgb.data()), rgb.size())) return false;
  auto* rgba = static_cast<unsigned char*>(malloc(count * 4));
  if (!rgba) return false;
  for (size_t i = 0; i < count; ++i) {
    for (size_t c = 0; c < 3; ++c) rgba[4 * i + c] = rgb[3 * i + c];
    rgba[4 * i + 3] = 0;
  }
  *out = rgba; *width = d[0]; *height = d[1];
  return true;
}

int main(int argc, char** argv)
{
  if (argc != 3) {
    printf("Usage: %s <path to image> <repeat>\n", argv[0]);
    return 1;
  }

  errno = 0; char* end;
  const long cycles = strtol(argv[2], &end, 10);
  if (errno || end == argv[2] || *end || cycles <= 0 || cycles > INT_MAX) {
    fprintf(stderr, "Error: repeat must be a positive integer\n"); return 1;
  }
  const int iCycles = static_cast<int>(cycles);
  const float fSigma = 10.0f;         // filter sigma (blur factor)
  const int iOrder = 0;               // filter order
  unsigned int uiMaxImageWidth = 1920;   // Image width
  unsigned int uiMaxImageHeight = 1080;  // Image height
  unsigned int uiImageWidth = 0;
  unsigned int uiImageHeight = 0;
  unsigned int* uiInput = NULL;       // Host buffer to hold input image data
  unsigned int* uiTmp = NULL;        // Host buffer to hold intermediate image data
  unsigned int* uiOutput = NULL;      // Host buffer to hold output image data

  bool status = LoadImage(argv[1], (unsigned char **)&uiInput, &uiImageWidth, &uiImageHeight);
  if (!status) { fprintf(stderr, "Error: invalid or missing image\n"); return 1; }

  printf("Image Width = %i, Height = %i, bpp = %lu\n\n",
         uiImageWidth, uiImageHeight, sizeof(unsigned int)<<3);

  if (uiImageWidth > uiMaxImageWidth || uiImageHeight > uiMaxImageHeight) {
    printf("Error: Image Dimensions exceed the maximum values");
    status = 0;
  }
  if (!status) {
     free(uiInput);
     return 1;
  }


  // Allocate intermediate and output host image buffers
  size_t szBuff = (size_t)uiImageWidth * uiImageHeight;
  size_t szBuffBytes = szBuff * sizeof (unsigned int);
  uiTmp = (unsigned int*)malloc(szBuffBytes);
  uiOutput = (unsigned int*)malloc(szBuffBytes);
  if (!uiTmp || !uiOutput) {
    free(uiInput); free(uiTmp); free(uiOutput); return 1;
  }
  printf("Allocate Host Image Buffers...\n"); 

  // init filter coefficients
  PreProcessGaussParms (fSigma, iOrder, &GP);


{
  // Warmup call to assure OpenCL driver is awake
  GPUGaussianFilterRGBA(uiInput, uiTmp, uiOutput, uiImageWidth, uiImageHeight, &GP);

  // Start round-trip timer and process iCycles loops on the GPU
  printf("\nRunning GPUGaussianFilterRGBA for %d cycles...\n\n", iCycles);
  double time = 0.0;

  for (int i = 0; i < iCycles; i++)
  {
    time += GPUGaussianFilterRGBA(uiInput, uiTmp, uiOutput,
                                  uiImageWidth, uiImageHeight, &GP);
  }

  printf("Average execution time of kernels: %f (s)\n", (time * 1e-9f) / iCycles);
}

  // Compute on host 
  unsigned int* uiGolden = (unsigned int*)malloc(szBuffBytes);
  if (!uiGolden) { free(uiInput); free(uiTmp); free(uiOutput); return 1; }
  HostRecursiveGaussianRGBA(uiInput, uiTmp, uiGolden, uiImageWidth, uiImageHeight, &GP);

  printf("Comparing Serial Result to CPU Result...\n"); 
  shrBOOL bMatch = shrCompareuit(uiGolden, uiOutput, szBuff, 1.0f, 0.01f);
  printf("\nSerial Result %s CPU Result within tolerance...\n", (bMatch == shrTRUE) ? "matches" : "DOESN'T match"); 

  free(uiGolden);
  free(uiInput);
  free(uiTmp);
  free(uiOutput);
  return bMatch == shrTRUE ? 0 : 1;
}
