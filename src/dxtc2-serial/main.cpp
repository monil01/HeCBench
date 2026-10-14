/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

// *********************************************************************
// Demo application for realtime DXT1 compression based on the OpenCL
// DXTC sample
// *********************************************************************

#include <stdio.h>
#include <stdlib.h>
#include <float.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include <string>
#include <cctype>
#include "dds.h"
#include "permutations.h"
#include "block.h"
#include "shrUtils.h"

#define ERROR_THRESHOLD 0.02f
#define NUM_THREADS     64      // Number of threads per work group.

typedef struct { float x; float y; float z; float w; } float4 ;
typedef struct { uint x; uint y; uint z; uint w;} uint4 ;
#include "kernel.cpp"

// The unchanged SDK reader can loop forever at truncated-header EOF and
// allocate from unchecked dimensions. Validate first, then retain its actual
// RGB->RGBA byte conversion and utility linkage for every accepted image.
static bool ppmToken(FILE* f,std::string& token) {
  token.clear();
  int c;
  for (;;) {
    c=fgetc(f);
    if (c==EOF) return false;
    if (c=='#') { while ((c=fgetc(f))!=EOF && c!='\n') {} continue; }
    if (!isspace((unsigned char)c)) break;
  }
  do {
    if (token.size()>63) return false;
    token+=(char)c;
    c=fgetc(f);
  } while (c!=EOF && !isspace((unsigned char)c));
  return c!=EOF;
}
static bool ppmPreflight(const char* path) {
  FILE* f=fopen(path,"rb");
  if (!f) return false;
  std::string token;
  bool ok=ppmToken(f,token) && token=="P6";
  unsigned long values[3]={0,0,0};
  for (int i=0;i<3 && ok;++i) {
    ok=ppmToken(f,token);
    char* end;
    errno=0;
    values[i]=strtoul(token.c_str(),&end,10);
    ok=ok && !errno && end!=token.c_str() && !*end && token[0]!='-';
  }
  long payload=ftell(f);
  if (fseek(f,0,SEEK_END)) ok=false;
  long length=ftell(f);
  ok=ok && values[0]>0 && values[1]>0 && values[0]<=16384 && values[1]<=16384 &&
     values[2]>0 && values[2]<=255 && payload>=0 && length>=payload &&
     (unsigned long)(length-payload)>=values[0]*values[1]*3UL;
  fclose(f);
  return ok;
}


// Main function
// *********************************************************************
int main(int argc, char** argv) 
{
  setvbuf(stdout,NULL,_IOLBF,0);
  if (argc != 4) {
    printf("Usage: %s <path to image> <path to reference image> <repeat>\n", argv[0]);
    return 1;
  }
  const char* image_path = argv[1];
  assert(image_path != NULL);

  const char* reference_image_path = argv[2];
  assert(reference_image_path != NULL);

  char* end;
  errno=0;
  long requested=strtol(argv[3],&end,10);
  if (end==argv[3] || *end || errno || requested<=0 || requested>INT_MAX) {
    fprintf(stderr,"Invalid repeat count\n"); return 1;
  }
  const int numIterations=(int)requested;

  unsigned int width, height;
  unsigned int* h_img = NULL;

  // load image 
  if (!ppmPreflight(image_path) ||
      !shrLoadPPM4ub(image_path, (unsigned char **)&h_img, &width, &height)) {
    printf("Error, unable to open source image file <%s>\n", image_path);

    exit(EXIT_FAILURE);
  }

  if (!width || !height || width % 4 != 0 || height % 4 != 0) {
    printf("Error: the image dimensions must be a multiple of 4.\n");
    free(h_img);
    exit(EXIT_FAILURE);
  }

  if (width > 16384 || height > 16384) {
    printf("Error: the image dimensions exceed the maximum values.\n");
    free(h_img);
    exit(EXIT_FAILURE);
  }

  printf("Loaded '%s', %d x %d pixels\n\n", image_path, width, height);

  // Convert linear image to block linear. 
  const unsigned int memSize = width * height;
  const unsigned int memSizeByte = memSize * sizeof(unsigned int);
  unsigned int* block_image = (unsigned int*)malloc(memSizeByte);
  if (!block_image) { free(h_img); fprintf(stderr,"Allocation failed\n"); return 1; }

  // Convert linear image to block linear. 
  for(unsigned int by = 0; by < height/4; by++) {
    for(unsigned int bx = 0; bx < width/4; bx++) {
      for (int i = 0; i < 16; i++) {
        const int x = i & 3;
        const int y = i / 4;
        block_image[(by * width/4 + bx) * 16 + i] = 
          ((unsigned int *)h_img)[(by * 4 + y) * 4 * (width/4) + bx * 4 + x];
      }
    }
  }

  // Compute permutations.
  unsigned int permutations[1024];
  computePermutations(permutations);

  const unsigned int compressedSize = (width / 4) * (height / 4) * 8;
  unsigned int * h_result = (unsigned int*)malloc(compressedSize);
  if (!h_result) { free(block_image); free(h_img); fprintf(stderr,"Allocation failed\n"); return 1; }

{
  // Determine launch configuration and run timed computation numIterations times
  int blocks = width / 4 * height / 4;

  // Restrict the numbers of blocks to launch on low end GPUs to avoid kernel timeout
  unsigned int compute_units = 24;
  int blocksPerLaunch = MIN(blocks, 768 * (int)compute_units);

  printf("\nRunning DXT Compression on %u x %u image...\n", width, height);
  printf("\n%u Workgroups, %u Work Items per Workgroup, %u Work Items in NDRange...\n\n", 
      blocks, NUM_THREADS, blocks * NUM_THREADS);

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < numIterations; ++i) {
    for( int j=0; j<blocks; j+= blocksPerLaunch ) {
      int grid = MIN( blocksPerLaunch, blocks-j );
      for (int team=0;team<grid;++team) compressBlock(block_image,permutations,h_result,j+team);
    }
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (us)\n", (time * 1e-3f) / numIterations);
}

  // Write DDS file.
  FILE* fp = NULL;
  std::string output_filename=image_path;
  if (output_filename.size()<3) { free(block_image);free(h_result);free(h_img);return 1; }
  output_filename.replace(output_filename.size()-3,3,"dds");
  if (output_filename==reference_image_path) {
    fprintf(stderr,"Output would overwrite reference\n");free(block_image);free(h_result);free(h_img);return 1;
  }
  fp=fopen(output_filename.c_str(),"wb");
  if (!fp) { fprintf(stderr,"Unable to open output\n");free(block_image);free(h_result);free(h_img);return 1; }

  DDSHeader header;
  header.fourcc = FOURCC_DDS;
  header.size = 124;
  header.flags  = (DDSD_WIDTH|DDSD_HEIGHT|DDSD_CAPS|DDSD_PIXELFORMAT|DDSD_LINEARSIZE);
  header.height = height;
  header.width = width;
  header.pitch = compressedSize;
  header.depth = 0;
  header.mipmapcount = 0;
  memset(header.reserved, 0, sizeof(header.reserved));
  header.pf.size = 32;
  header.pf.flags = DDPF_FOURCC;
  header.pf.fourcc = FOURCC_DXT1;
  header.pf.bitcount = 0;
  header.pf.rmask = 0;
  header.pf.gmask = 0;
  header.pf.bmask = 0;
  header.pf.amask = 0;
  header.caps.caps1 = DDSCAPS_TEXTURE;
  header.caps.caps2 = 0;
  header.caps.caps3 = 0;
  header.caps.caps4 = 0;
  header.notused = 0;

  bool write_ok=fwrite(&header,sizeof(DDSHeader),1,fp)==1;
  write_ok=(fwrite(h_result,compressedSize,1,fp)==1) && write_ok;
  write_ok=(fclose(fp)==0) && write_ok;
  if (!write_ok) { fprintf(stderr,"Output write failed\n");free(block_image);free(h_result);free(h_img);return 1; }

  // Make sure the generated image matches the reference image (regression check)
  printf("\nComparing against Host/C++ computation...\n");     

  // read in the reference image from file
#ifdef WIN32
  fopen_s(&fp, reference_image_path, "rb");
#else
  fp = fopen(reference_image_path, "rb");
#endif
  DDSHeader reference_header;
  if (!fp || fread(&reference_header,sizeof(reference_header),1,fp)!=1 ||
      reference_header.fourcc!=FOURCC_DDS || reference_header.size!=124 ||
      reference_header.width!=width || reference_header.height!=height ||
      reference_header.pf.fourcc!=FOURCC_DXT1) {
    if (fp) fclose(fp);
    fprintf(stderr,"Invalid reference DDS\n");free(block_image);free(h_result);free(h_img);return 1;
  }
  unsigned int referenceSize = (width / 4) * (height / 4) * 8;
  unsigned int * reference = (unsigned int *)malloc(referenceSize);
  if (!reference || fread(reference,referenceSize,1,fp)!=1) {
    fclose(fp);free(reference);free(block_image);free(h_result);free(h_img);
    fprintf(stderr,"Truncated reference DDS or allocation failed\n");return 1;
  }
  fclose(fp);

  // compare the reference image data to the sample/generated image
  float rms = 0;
  for (unsigned int y = 0; y < height; y += 4)
  {
    for (unsigned int x = 0; x < width; x += 4)
    {
      // binary comparison of data
      unsigned int referenceBlockIdx = ((y/4) * (width/4) + (x/4));
      unsigned int resultBlockIdx = ((y/4) * (width/4) + (x/4));
      int cmp = compareBlock(((BlockDXT1 *)h_result) + resultBlockIdx, ((BlockDXT1 *)reference) + referenceBlockIdx);

      // log deviations, if any
      if (cmp != 0.0f) 
      {
        compareBlock(((BlockDXT1 *)h_result) + resultBlockIdx, ((BlockDXT1 *)reference) + referenceBlockIdx);
        //printf("Deviation at (%d, %d):\t%f rms\n", x/4, y/4, float(cmp)/16/3);
      }
      rms += cmp;
    }
  }
  rms /= width * height * 3;
  printf("RMS(reference, result) = %f\n\n", rms);

  // Free host memory
  free(block_image);
  free(h_result);
  free(h_img);
  free(reference);

  // finish
  if (rms <= ERROR_THRESHOLD) 
    printf("PASS\n"); 
  else
    printf("FAIL\n");

  return rms > ERROR_THRESHOLD;
}
