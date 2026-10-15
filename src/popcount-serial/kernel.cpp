#include "kernel.h"
#define m1 0x5555555555555555
#define m2 0x3333333333333333
#define m4 0x0f0f0f0f0f0f0f0f
#define h01 0x0101010101010101

void pc1(const unsigned long* data, int* result, int length) {
  for (int i = 0; i < length; i++) {
       unsigned long x = data[i];
       x -= (x >> 1) & m1;             //put count of each 2 bits into those 2 bits
       x = (x & m2) + ((x >> 2) & m2); //put count of each 4 bits into those 4 bits 
       x = (x + (x >> 4)) & m4;        //put count of each 8 bits into those 8 bits 
       x += x >>  8;  //put count of each 16 bits into their lowest 8 bits
       x += x >> 16;  //put count of each 32 bits into their lowest 8 bits
       x += x >> 32;  //put count of each 64 bits into their lowest 8 bits
       result[i] = x & 0x7f;
    }
}

void pc2(const unsigned long* data, int* result, int length) {
  for (int i = 0; i < length; i++) {
      unsigned long x = data[i];
      x -= (x >> 1) & m1;             //put count of each 2 bits into those 2 bits
      x = (x & m2) + ((x >> 2) & m2); //put count of each 4 bits into those 4 bits 
      x = (x + (x >> 4)) & m4;        //put count of each 8 bits into those 8 bits 
      result[i] = (x * h01) >> 56;  //returns left 8 bits of x + (x<<8) + (x<<16) + (x<<24) + ... 
    }
}

void pc3(const unsigned long* data, int* result, int length) {
  for (int i = 0; i < length; i++) {
        char count;
        unsigned long x = data[i];
        for (count=0; x; count++) x &= x - 1;
        result[i] = count;
    }
}

void pc4(const unsigned long* data, int* result, int length) {
  for (int i = 0; i < length; i++) {
        unsigned long x = data[i];
        char cnt = 0;
        for (char i = 0; i < 64; i++)
        {
          cnt = cnt + (x & 0x1);
          x = x >> 1;
        }
        result[i] = cnt;
    }
}

void pc5(const unsigned long* data, int* result, int length) {
  for (int i = 0; i < length; i++) {
      unsigned long x = data[i];
      const unsigned char lut[256] = { 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,1,2,2,3,2,3,3,4,2,3,3,4,3,4,4,5,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,2,3,3,4,3,4,4,5,3,4,4,5,4,5,5,6,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,3,4,4,5,4,5,5,6,4,5,5,6,5,6,6,7,4,5,5,6,5,6,6,7,5,6,6,7,6,7,7,8};

      unsigned char i1 = lut[(x & 0xFF)];
      unsigned char i2 = lut[(x >> 8) & 0xFF];
      unsigned char i3 = lut[(x >> 16) & 0xFF];
      unsigned char i4 = lut[(x >> 24) & 0xFF];
      unsigned char i5 = lut[(x >> 32) & 0xFF];
      unsigned char i6 = lut[(x >> 40) & 0xFF];
      unsigned char i7 = lut[(x >> 48) & 0xFF];
      unsigned char i8 = lut[(x >> 56) & 0xFF];
      result[i] = (i1+i2)+(i3+i4)+(i5+i6)+(i7+i8);
    }
}

void pc6(const unsigned long* data, int* result, int length) {
  for (int i = 0; i < length; i++) {
        result[i] = __builtin_popcountll(data[i]);
    }
}
