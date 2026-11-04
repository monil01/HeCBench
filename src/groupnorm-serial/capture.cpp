#include "capture.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

// Observation only, outside all timed regions. A prior capture is reused only
// after comparing EVERY actual byte; discrepancies fail rather than overwrite.
void capture_field(const char* root, uint64_t B,uint64_t C,uint64_t H,
                   uint64_t W,uint64_t G,const char* field,const float* data,
                   size_t count,const char* event) {
    if (!root) return;
    std::string dir = std::string(root) + "/" + std::to_string(B) + "_" +
        std::to_string(C) + "_" + std::to_string(H) + "_" + std::to_string(W) +
        "_" + std::to_string(G);
    std::filesystem::create_directories(dir);
    std::string path = dir + "/" + field + ".f32";
    FILE* f = std::fopen(path.c_str(), "rb");
    bool reused = f != nullptr;
    size_t bytes = count * sizeof(float);
    if (f) {
        unsigned char block[65536];
        const unsigned char* actual = reinterpret_cast<const unsigned char*>(data);
        size_t at = 0;
        bool equal = true;
        while (at < bytes) {
            size_t n = bytes-at < sizeof block ? bytes-at : sizeof block;
            if (std::fread(block,1,n,f) != n || std::memcmp(block,actual+at,n)) {
                equal = false; break;
            }
            at += n;
        }
        if (std::fgetc(f) != EOF) equal = false;
        std::fclose(f);
        if (!equal) throw std::runtime_error("whole capture mismatch: " + path);
    } else {
        f = std::fopen(path.c_str(), "wbx");
        if (!f) throw std::runtime_error("cannot create " + path);
        bool ok = std::fwrite(data,sizeof(float),count,f) == count;
        if (std::fclose(f)) ok = false;
        if (!ok) throw std::runtime_error("capture write failed: " + path);
    }
    std::printf("capture %s %s %zu bytes %s\n",event,field,bytes,
                reused ? "whole-byte-identical" : "written");
}
