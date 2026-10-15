#pragma once
#include "chacha20.h"
struct KernelState {uint32_t words[16];uint8_t keystream[64];size_t position;};
void hex_to_raw(const char* src,int n,uint8_t* dst,const uint8_t* table,int lane,int lanes);
void test_keystreams(const char* key,const char* nonce,const char* stream,const uint8_t* table,
                    uint8_t* raw_key,uint8_t* raw_nonce,uint8_t* raw_stream,uint8_t* result,
                    int key_size,int nonce_size,int stream_size,KernelState* capture=nullptr);
