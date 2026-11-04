/**********************************************************************
  Copyright ©2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  •   Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  •   Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/


#include "sobel.h"
#include "bitmap_guard.h"
#include "state_io.h"
#include <climits>
#include <string>


static bool compare(const float *refData, const float *data,
                    const int length, const float epsilon = 1e-6f)
{
  float error = 0.0f;
  float ref = 0.0f;
  bool identical = true;
  for(int i = 0; i < length; ++i)
  {
    float diff = refData[i] - data[i];
    identical = identical && refData[i] == data[i];
    //if (diff != 0) printf("mismatch @%d: %f %f\n", i, refData[i] , data[i]);
    error += diff * diff;
    ref += refData[i] * refData[i];
  }
  float normRef = sqrtf((float) ref);
  if (ref == 0.0f)
  {
    return identical;
  }
  float normError = sqrtf((float) error);
  error = normError / normRef;
  return error < epsilon;
}

int main(int argc, char * argv[])
{
  if (argc != 3) {
    printf("Usage: %s <path to file> <repeat>\n", argv[0]);
    return 1;
  }
  const char* filePath = argv[1];
  int iterations;
  try{std::size_t used=0;iterations=std::stoi(argv[2],&used);if(used!=std::strlen(argv[2])||iterations<=0)return 1;}catch(...){return 1;}
  if(!sobel_bitmap_guard(filePath)){std::fprintf(stderr,"Invalid or unsupported source BMP\n");return 1;}

  // load input bitmap image
  SDKBitMap inputBitmap;

  inputBitmap.load(filePath);

  // error if image did not load
  if(!inputBitmap.isLoaded())
  {
    printf("Failed to load input image!");
    return SDK_FAILURE;
  }

  // get width and height of input image
  const int height = inputBitmap.getHeight();
  const int width = inputBitmap.getWidth();
  const int pixelSize = sizeof(uchar4);
  const int imageSize = width * height * pixelSize;
  printf("Image height = %d and width = %d\n", height, width);

  // allocate memory for input image data
  uchar4 *inputImageData  = (uchar4*) malloc (imageSize);
  if (inputImageData == NULL){std::fprintf(stderr,"Failed input allocation\n");return 1;}

  // allocate memory for output image data
  uchar4 *outputImageData = (uchar4*) malloc (imageSize);
  if (outputImageData == NULL){std::fprintf(stderr,"Failed output allocation\n");free(inputImageData);return 1;}

  // initialize the output
  memset(outputImageData, 0, imageSize);

  // get the pointer to pixel data
  uchar4 *pixelData = inputBitmap.getPixels();
  if(pixelData == NULL){free(inputImageData);free(outputImageData);return 1;}

  // Copy pixel data into inputImageData
  memcpy(inputImageData, pixelData, imageSize);

  // allocate memory for verification output
  uchar4* verificationOutput = (uchar4*) malloc (imageSize);
  if (verificationOutput == NULL){free(inputImageData);free(outputImageData);return 1;}

  // initialize the output
  memset(verificationOutput, 0, imageSize);

  printf("Executing kernel for %d iterations", iterations);
  printf("-------------------------------------------\n");

  {
    auto start = std::chrono::steady_clock::now();

    for(int i = 0; i < iterations; i++)
    {
      sobel_filter(inputImageData,outputImageData,width,height);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / iterations);
  }

  // reference implementation
  reference (verificationOutput, inputImageData, width, height, pixelSize);

  float *outputDevice = (float*) malloc (imageSize * sizeof(float));
  if (outputDevice == NULL){free(inputImageData);free(outputImageData);free(verificationOutput);return 1;}

  float *outputReference = (float*) malloc (imageSize * sizeof(float));

  if (outputReference == NULL){free(inputImageData);free(outputImageData);free(verificationOutput);free(outputDevice);return 1;}

  // copy uchar data to float array
  for(int i = 0; i < (int)(width * height); i++)
  {
    outputDevice[i * 4 + 0] = outputImageData[i].x;
    outputDevice[i * 4 + 1] = outputImageData[i].y;
    outputDevice[i * 4 + 2] = outputImageData[i].z;
    outputDevice[i * 4 + 3] = outputImageData[i].w;

    outputReference[i * 4 + 0] = verificationOutput[i].x;
    outputReference[i * 4 + 1] = verificationOutput[i].y;
    outputReference[i * 4 + 2] = verificationOutput[i].z;
    outputReference[i * 4 + 3] = verificationOutput[i].w;
  }

  // compare the results and see if they match
  bool ok=compare(outputReference, outputDevice, imageSize);
  bool captured=sobel_state(width,height,iterations,inputImageData,outputImageData,verificationOutput,outputDevice,outputReference);
  if(ok)
    printf("PASS\n");
  else
    printf("FAIL\n");

  free(outputDevice);
  free(outputReference);
  free(verificationOutput);
  free(inputImageData);
  free(outputImageData);
  return ok&&captured?SDK_SUCCESS:SDK_FAILURE;
}
