#ifndef SOBEL_SERIAL_BITMAP_GUARD_H
#define SOBEL_SERIAL_BITMAP_GUARD_H
#include <cstdint>
#include <cstdio>
#include <cstring>
// Preflight the safe domain of the unchanged source SDKBitMap reader.
// Not a general BMP decoder: fixed headers, no padding, positive stored rows.
inline bool sobel_bitmap_guard(const char* path){
  FILE* f=std::fopen(path,"rb");if(!f)return false;
  unsigned char h[54];bool ok=std::fread(h,1,54,f)==54;
  if(std::fseek(f,0,SEEK_END))ok=false;
  long actual=std::ftell(f);if(std::fclose(f))ok=false;
  if(!ok)return false;
  auto u16=[&](int at){return unsigned(h[at])+(unsigned(h[at+1])<<8);};
  auto u32=[&](int at){return std::uint32_t(h[at])|(std::uint32_t(h[at+1])<<8)|(std::uint32_t(h[at+2])<<16)|(std::uint32_t(h[at+3])<<24);};
  std::uint32_t width=u32(18),height=u32(22),bits=u16(28),offset=bits==8?1078:54;
  if(h[0]!='B'||h[1]!='M'||u32(14)!=40||u16(26)!=1||u32(30)!=0||(bits!=8&&bits!=24))return false;
  if(!width||!height||width>16384||height>16384||width%4)return false;
  std::uint64_t size=offset+std::uint64_t(width)*height*(bits/8);
  return u32(10)==offset&&u32(2)==size&&actual>=0&&std::uint64_t(actual)==size;
}
#endif
