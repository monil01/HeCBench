#pragma once
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// Minimal classic TIFF reader for the exact upstream uncompressed rasters.
// Supports either byte order and chunky or planar strips. Rejects unsupported
// encodings explicitly instead of silently substituting input values.
struct Raster {
  std::ifstream file;
  bool little;
  int width, height, bands, bits, planar;
  unsigned rows;
  std::vector<uint32_t> offsets, sizes;
  uint32_t number(const unsigned char* p, int bytes) const {
    uint32_t v = 0;
    for (int i = 0; i < bytes; ++i)
      v |= uint32_t(p[i]) << (8 * (little ? i : bytes - i - 1));
    return v;
  }
  void read(uint64_t pos, unsigned char* dst, size_t size) {
    file.clear(); file.seekg(pos);
    if (!file.read(reinterpret_cast<char*>(dst), size))
      throw std::runtime_error("Truncated TIFF raster");
  }
  explicit Raster(const std::string& path): file(path, std::ios::binary) {
    if (!file) throw std::runtime_error("Can't open raster: " + path);
    unsigned char h[8]; read(0, h, 8);
    little = h[0] == 'I' && h[1] == 'I';
    if ((!little && !(h[0] == 'M' && h[1] == 'M')) || number(h+2,2) != 42)
      throw std::runtime_error("Expected classic TIFF: " + path);
    uint32_t dir = number(h+4,4);
    unsigned char n[2]; read(dir,n,2);
    const unsigned entries = number(n,2);
    std::map<int,std::vector<uint32_t>> tags;
    for (unsigned i=0; i<entries; ++i) {
      unsigned char e[12]; read(uint64_t(dir)+2+i*12,e,12);
      int tag=number(e,2), type=number(e+2,2);
      unsigned count=number(e+4,4);
      if (type != 3 && type != 4) continue;
      int bytes=type==3?2:4;
      if (count > 10000000) throw std::runtime_error("Invalid TIFF tag count");
      std::vector<unsigned char> data(size_t(count)*bytes);
      if (data.size()<=4) std::copy(e+8,e+8+data.size(),data.begin());
      else read(number(e+8,4),data.data(),data.size());
      for (unsigned j=0;j<count;++j) tags[tag].push_back(number(data.data()+j*bytes,bytes));
    }
    auto get=[&](int tag,uint32_t fallback) {return tags[tag].empty()?fallback:tags[tag][0];};
    width=get(256,0); height=get(257,0); bands=get(277,1);
    bits=get(258,0); planar=get(284,1); rows=get(278,height);
    offsets=tags[273]; sizes=tags[279];
    if (width<=0 || height<=0 || bands<=0 || rows==0 || get(259,1)!=1 ||
        (bits!=8 && bits!=16) || (planar!=1 && planar!=2) || offsets.empty() ||
        offsets.size()!=sizes.size()) throw std::runtime_error("Unsupported TIFF layout: "+path);
    for (auto b:tags[258]) if (b!=unsigned(bits)) throw std::runtime_error("Mixed TIFF sample sizes");
  }
  template<typename T> void window(int start, int count, T* out) {
    if (start<0 || count<=0 || start+count>height || sizeof(T)*8!=unsigned(bits))
      throw std::runtime_error("Invalid raster read window/type");
    const size_t strip_rows=(uint64_t(height)+rows-1)/rows;
    const int samples=planar==1?bands:1, bytes=bits/8;
    std::vector<unsigned char> row(size_t(width)*samples*bytes);
    for (int b=0;b<(planar==1?1:bands);++b) for(int y=0;y<count;++y) {
      const size_t strip=(start+y)/rows + b*strip_rows;
      const size_t local=(start+y)%rows;
      if (strip>=offsets.size() || (local+1)*row.size()>sizes[strip])
        throw std::runtime_error("Invalid TIFF strip extent");
      read(uint64_t(offsets[strip])+local*row.size(),row.data(),row.size());
      for(int x=0;x<width;++x) for(int s=0;s<samples;++s) {
        uint32_t v=number(row.data()+(size_t(x)*samples+s)*bytes,bytes);
        if (bits==16 && v>=32768) out[x+size_t(y)*width+size_t(b+s)*width*count]=T(int(v)-65536);
        else out[x+size_t(y)*width+size_t(b+s)*width*count]=T(v);
      }
    }
  }
};
