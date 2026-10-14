#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cerrno>
#include <climits>

#include "aes.h"
#include "SDKBitMap.h"
#include "bitmap_guard.h"
#include "kernels.cpp"
#include "reference.cpp"
#include "utils.cpp"

int main(int argc, char * argv[])
{
  if (argc != 4) {
    printf("Usage: %s <iterations> <0 or 1> <path to bitmap image file>\n", argv[0]);
    printf("0=encrypt, 1=decrypt\n");
    return 1;
  }

  const unsigned int keySizeBits = 128;
  const unsigned int rounds = 10;
  const unsigned int seed = 123;

  char *end = nullptr;
  errno = 0;
  const long parsedIterations = strtol(argv[1], &end, 10);
  if (errno || *end || end == argv[1] || parsedIterations <= 0 || parsedIterations > INT_MAX) {
    fprintf(stderr, "Iterations must be a positive integer.\n");
    return 1;
  }
  if (strcmp(argv[2], "0") != 0 && strcmp(argv[2], "1") != 0) {
    fprintf(stderr, "Mode must be 0 (encrypt) or 1 (decrypt).\n");
    return 1;
  }
  const int iterations = (int)parsedIterations;
  const bool decrypt = argv[2][0] == '1';
  const char* filePath = argv[3];

  if (!bitmapPreflight(filePath)) return 1;
  SDKBitMap image;
  image.load(filePath);
  const int width  = image.getWidth();
  const int height = image.getHeight();

  /* check condition for the bitmap to be initialized */
  if (width <= 0 || height <= 0) return 1;

  std::cout << "Image width and height: " 
            << width << " " << height << std::endl;

  uchar4 *pixels = image.getPixels();

  unsigned int sizeBytes = width*height*sizeof(uchar);
  uchar *input = (uchar*)malloc(sizeBytes); 
  if (!input) return 1;

  /* initialize the input array, do NOTHING but assignment when decrypt*/
  if (decrypt)
    convertGrayToGray(pixels, input, height, width);
  else
    convertColorToGray(pixels, input, height, width);

  unsigned int keySize = keySizeBits/8; // 1 Byte = 8 bits

  unsigned int keySizeBytes = keySize*sizeof(uchar);

  uchar *key = (uchar*)malloc(keySizeBytes);
  if (!key) { free(input); return 1; }

  fillRandom(key, keySize, 1, 0, 255, seed); 

  // expand the key
  unsigned int explandedKeySize = (rounds+1)*keySize;

  unsigned int explandedKeySizeBytes = explandedKeySize*sizeof(uchar);

  uchar *expandedKey = (uchar*)malloc(explandedKeySizeBytes);
  uchar *roundKey    = (uchar*)malloc(explandedKeySizeBytes);
  if (!expandedKey || !roundKey) {
    free(input); free(key); free(expandedKey); free(roundKey);
    return 1;
  }

  keyExpansion(key, expandedKey, keySize, explandedKeySize);
  for(unsigned int i = 0; i < rounds+1; ++i)
  {
    createRoundKey(expandedKey + keySize*i, roundKey + keySize*i);
  }

  // save device result
  uchar* output = (uchar*)malloc(sizeBytes);
  if (!output) {
    free(input); free(key); free(expandedKey); free(roundKey);
    return 1;
  }

  std::cout << "Executing kernel for " << iterations 
            << " iterations" << std::endl;
  std::cout << "-------------------------------------------" << std::endl;

{
  auto start = std::chrono::steady_clock::now();

  for(int i = 0; i < iterations; i++)
  {
    if (decrypt) 
      AESDecrypt(
        (uchar4*)output,
        (uchar4*)input,
        (uchar4*)roundKey,
        rsbox,
        width, height, rounds);
    else
      AESEncrypt(
        (uchar4*)output,
        (uchar4*)input,
        (uchar4*)roundKey,
        sbox,
        width, height, rounds);
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / iterations << " (s)\n";

}

  // Verify
  uchar *verificationOutput = (uchar *) malloc(sizeBytes);
  if (!verificationOutput) {
    free(input); free(key); free(expandedKey); free(roundKey); free(output);
    return 1;
  }

  reference(verificationOutput, input, roundKey, explandedKeySize, 
      width, height, decrypt, rounds, keySize);

  /* compare the results and see if they match */
  if(memcmp(output, verificationOutput, sizeBytes) == 0)
    std::cout<<"Pass\n";
  else
    std::cout<<"Fail\n";

  /* release program resources (input memory etc.) */
  if(input) free(input);

  if(key) free(key);

  if(expandedKey) free(expandedKey);

  if(roundKey) free(roundKey);

  if(output) free(output);

  if(verificationOutput) free(verificationOutput);

  return 0;
}
