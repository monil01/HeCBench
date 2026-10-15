#ifndef MD5HASH_SERIAL_HASH_H
#define MD5HASH_SERIAL_HASH_H
#include <string>
void md5_bytes(const unsigned char*,unsigned int,unsigned int*);
int FindKeyspaceSize(int,int);
void IndexToKey(unsigned int,int,int,unsigned char[8]);
std::string AsHex(unsigned char*,int);
void FindKeyWithDigest_CPU(const unsigned int[4],int,int,int*,unsigned char[8],unsigned int[4]);
void FindKeyWithDigest_GPU(const unsigned int[4],int,int,int*,unsigned char[8],unsigned int[4]);
#endif
