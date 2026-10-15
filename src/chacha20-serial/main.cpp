#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cerrno>
#include <climits>
#include <string>
#include "kernels.h"

static bool save(const char* dir,const char* name,const void* data,size_t bytes) {
  if(!dir) return true;
  const std::string path=std::string(dir)+"/"+name;
  FILE* f=fopen(path.c_str(),"wb"); if(!f) return false;
  bool ok=fwrite(data,1,bytes,f)==bytes;
  return fclose(f)==0 && ok;
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  errno=0;char* end=nullptr;
  const long parsed=strtol(argv[1],&end,10);
  if(errno || end==argv[1] || *end || parsed<=0 || parsed>INT_MAX) {
    fprintf(stderr,"repeat must be a positive signed integer\n");return 1;
  }
  const int repeat=static_cast<int>(parsed);

  // Initialize lookup table
  uint8_t char_to_uint[256]={};
  for (int i = 0; i < 10; i++) char_to_uint[i + '0'] = i;
  for (int i = 0; i < 26; i++) char_to_uint[i + 'a'] = i + 10;
  for (int i = 0; i < 26; i++) char_to_uint[i + 'A'] = i + 10;

  // Sample
  const char *key = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
  const char *nonce = "0001020304050607";
  const char *keystream = "f798a189f195e66982105ffb640bb7757f579da31602fc93ec01ac56f85ac3c134a4547b733b46413042c9440049176905d3be59ea1c53f15916155c2be8241a38008b9a26bc35941e2444177c8ade6689de95264986d95889fb60e84629c9bd9a5acb1cc118be563eb9b3a4a472f82e09a7e778492b562ef7130e88dfe031c79db9d4f7c7a899151b9a475032b63fc385245fe054e3dd5a97a5f576fe064025d3ce042c566ab2c507b138db853e3d6959660996546cc9c4a6eafdc777c040d70eaf46f76dad3979e5c5360c3317166a1c894c94a371876a94df7628fe4eaaf2ccb27d5aaae0ad7ad0f9d4b6ad3b54098746d4524d38407a6deb3ab78fab78c9";

  const int key_len = strlen(key);
  const int nonce_len = strlen(nonce);
  const int keystream_len = strlen(keystream);
  const int result_len = keystream_len / 2;

  uint8_t *raw_key = (uint8_t*) malloc (key_len/2);
  uint8_t *raw_nonce = (uint8_t*) malloc (nonce_len/2);
  uint8_t *raw_keystream = (uint8_t*) malloc (result_len);
  uint8_t *result = (uint8_t*) malloc (result_len);
  if(!raw_key || !raw_nonce || !raw_keystream || !result) {
    free(raw_key);free(raw_nonce);free(raw_keystream);free(result);return 2;
  }
  const char* evidence=getenv("CHACHA20_EVIDENCE_DIR");
  KernelState state={};

  {
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      for (int i = 0; i < result_len; i++)
        result[i] = 0;

      test_keystreams(
        key, nonce, keystream, char_to_uint, 
        raw_key, raw_nonce, raw_keystream, result,
        key_len, nonce_len, keystream_len, evidence && i==repeat-1 ? &state:nullptr);
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average execution time of kernels: %f (us)\n", (time * 1e-3f) / repeat);
  }

  int error = memcmp(result, raw_keystream, result_len);
  printf("%s\n", error ? "FAIL" : "PASS");
  bool saved=true;
  if(evidence) {
    saved=save(evidence,"key.bin",raw_key,key_len/2) && save(evidence,"nonce.bin",raw_nonce,nonce_len/2) &&
      save(evidence,"expected.bin",raw_keystream,result_len) && save(evidence,"cipher.bin",result,result_len) &&
      save(evidence,"state.bin",state.words,sizeof(state.words)) && save(evidence,"last-block.bin",state.keystream,64);
    const std::string counts="{\"repetitions\":"+std::to_string(repeat)+",\"teams\":1,\"lanes\":256,\"key_bytes\":32,\"nonce_bytes\":8,\"counter_bits\":64,\"rounds\":20,\"bytes_per_repeat\":"+std::to_string(result_len)+",\"position\":"+std::to_string(state.position)+"}\n";
    saved=save(evidence,"counts.json",counts.data(),counts.size()) && saved;
  }

  free(result);
  free(raw_keystream);
  free(raw_key);
  free(raw_nonce);

  return error || !saved ? 3:0;
}
