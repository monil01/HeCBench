#include "hash.h"
#include "state_io.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <cfloat>
#include <iostream>
#include <chrono>
#include <string>

int main(int argc, char** argv)
{
  if(argc!=3){std::fprintf(stderr,"Usage: %s <offload> <passes>\n",argv[0]);return 1;}
  int offload,passes;
  try{
    std::size_t used=0;offload=std::stoi(argv[1],&used);if(used!=std::strlen(argv[1]))return 1;
    used=0;passes=std::stoi(argv[2],&used);if(used!=std::strlen(argv[2])||passes<=0)return 1;
  }catch(...){return 1;}
  bool all_ok=true;
  bool verbose = true;

  for (int size = 1; size <= 4; size++) {
    //
    // Determine the shape/size of key space
    //
    const int sizes_byteLength[]  = { 7,  5,  6,  5};
    const int sizes_valsPerByte[] = {10, 35, 25, 70};

    const int byteLength = sizes_byteLength[size-1];
    const int valsPerByte = sizes_valsPerByte[size-1];

    char atts[1024];
    sprintf(atts, "%dx%d", byteLength, valsPerByte);

    if (verbose)
      std::cout << "Searching keys of length " << byteLength << " bytes "
        << "and " << valsPerByte << " values per byte" << std::endl;

    const int keyspace = FindKeyspaceSize(byteLength, valsPerByte);
    if (keyspace < 0)
    {
      std::cerr << "Error: more than 2^31 bits of entropy is unsupported.\n";
      return -1;
    }

    if (byteLength > 7)
    {
      std::cerr << "Error: more than 7 byte key length is unsupported.\n";
      return -1;
    }

    if (verbose)
      std::cout << "|keyspace| = " << keyspace << " ("<<int(keyspace/1e6)<<"M)" << std::endl;

    //
    // Choose a random key from the keyspace, and calculate its hash.
    //
    srandom(12345);

    for (int pass = 0 ; pass < passes ; ++pass)
    {
      int randomIndex = random() % keyspace;;
      unsigned char randomKey[8] = {0,0,0,0, 0,0,0,0};
      unsigned int randomDigest[4];
      IndexToKey(randomIndex, byteLength, valsPerByte, randomKey);
      md5_bytes(randomKey, byteLength, randomDigest);

      if (verbose)
      {
        std::cout << std::endl;
        std::cout << "--- iteration " << pass << " ---" << std::endl;
        std::cout << "Looking for random key:" << std::endl;
        std::cout << " randomIndex = " << randomIndex << std::endl;
        std::cout << " randomKey   = 0x" << AsHex(randomKey, 8/*byteLength*/) << std::endl;
        std::cout << " randomDigest= " << AsHex((unsigned char*)randomDigest, 16) << std::endl;
      }

      //
      // Use the GPU to brute force search the keyspace for this key.
      //
      unsigned int foundDigest[4] = {0,0,0,0};
      int foundIndex = -1;
      unsigned char foundKey[8] = {0,0,0,0, 0,0,0,0};

      auto start = std::chrono::steady_clock::now();
      if (offload == 0)
      {
        FindKeyWithDigest_CPU(randomDigest, byteLength, valsPerByte,
            &foundIndex, foundKey, foundDigest);
      }
      else
      {
        FindKeyWithDigest_GPU(randomDigest, byteLength, valsPerByte,
            &foundIndex, foundKey, foundDigest);
      }
      auto end = std::chrono::steady_clock::now();
      auto t = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

      //
      // Calculate the rate and add it to the results
      //
      double rate = double(keyspace) / (double(t)/1000) / 1.e9;
      if (verbose)
      {
        std::cout << "time = " << t << " ms, rate = " << rate << " GHash/sec\n";
      }

      //
      // Double check everything matches (index, key, hash).
      //
      if (foundIndex < 0)
      {
        std::cerr << "\nERROR: could not find a match.\n";
        rate = FLT_MAX;
      }
      else if (foundIndex != randomIndex)
      {
        std::cerr << "\nERROR: mismatch in key index found.\n";
        rate = FLT_MAX;
      }
      else if (foundKey[0] != randomKey[0] ||
          foundKey[1] != randomKey[1] ||
          foundKey[2] != randomKey[2] ||
          foundKey[3] != randomKey[3] ||
          foundKey[4] != randomKey[4] ||
          foundKey[5] != randomKey[5] ||
          foundKey[6] != randomKey[6] ||
          foundKey[7] != randomKey[7])
      {
        std::cerr << "\nERROR: mismatch in key value found.\n";
        rate = FLT_MAX;
      }
      else if (foundDigest[0] != randomDigest[0] ||
          foundDigest[1] != randomDigest[1] ||
          foundDigest[2] != randomDigest[2] ||
          foundDigest[3] != randomDigest[3])
      {
        std::cerr << "\nERROR: mismatch in digest of key.\n";
        rate = FLT_MAX;
      }
      else
      {
        if (verbose)
          std::cout << std::endl << "Successfully found match (index, key, hash):" << std::endl;
      }

      if (verbose)
      {
        std::cout << " foundIndex  = " << foundIndex << std::endl;
        std::cout << " foundKey    = 0x" << AsHex(foundKey, 8/*byteLength*/) << std::endl;
        std::cout << " foundDigest = " << AsHex((unsigned char*)foundDigest, 16) << std::endl;
        std::cout << std::endl;
      }
      if(!md5_state(size,pass,offload,passes,byteLength,valsPerByte,randomIndex,randomKey,randomDigest,foundIndex,foundKey,foundDigest))return 1;
      all_ok=all_ok&&(rate!=FLT_MAX);
      std::cout << ((rate == FLT_MAX) ? "FAIL" : "PASS") << std::endl;
    }
  }

  return all_ok?0:1;
}
