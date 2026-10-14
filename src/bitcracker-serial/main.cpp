// SPDX-License-Identifier: GPL-2.0-only
// CPU reference derived from BitCracker, Elena Ago / Massimo Bernaschi (2013-2017).
#include "crypto.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <getopt.h>
#include <cerrno>
#include <climits>
using Clock=std::chrono::steady_clock;
static double seconds(Clock::time_point start) { return std::chrono::duration<double>(Clock::now()-start).count(); }
struct Input { std::vector<uint8_t> salt,nonce,vmk,mac; };
static Input parse(const std::string& path) {
    std::ifstream f(path); std::string line;
    if (!f || !std::getline(f,line)) throw std::runtime_error("Cannot read input hash: "+path);
    if (!line.empty() && line.back()=='\r') line.pop_back();
    std::vector<std::string> fields; std::istringstream stream(line); std::string item;
    while (std::getline(stream,item,'$')) fields.push_back(item);
    if (fields.size()!=10 || fields[0]!="" || fields[1]!="bitlocker") throw std::runtime_error("Wrong hash format");
    // Like CUDA, user-password hash type is ignored; iteration/size contracts are fixed.
    if (fields[3]!="16" || fields[5]!="1048576" || fields[6]!="12" || fields[8]!="60")
        throw std::runtime_error("Wrong Salt/Iterations/Nonce/VMK parameter");
    Input in; in.salt=unhex(fields[4],16); in.nonce=unhex(fields[7],12);
    auto body=unhex(fields[9],60); in.mac.assign(body.begin(),body.begin()+16);
    in.vmk.assign(body.begin()+16,body.end());
    std::cout<<"Reading hash file \""<<path<<"\"\n";
    return in;
}
static void usage(const char* name) {
    std::cout<<"\nUsage: "<<name<<" -f <hash_file> -d <dictionary_file> [-b batch_size]\n"
             <<"Options:\n  -h\tShow this help\n  -f\tHashExtractor output\n"
             <<"  -d\tDictionary file (or - for stdin)\n  -b\tPassword batch size (default 60000)\n"
             <<"  --self-test\tSeparate SHA-256/AES known-answer smoke test\n"
             <<"  --probe\tWith -f/-d: print keys/plaintexts/tags for independent accuracy checking\n";
}
static int selftest() {
    uint8_t hash[32],cipher[16]; sha256({'a','b','c'},hash);
    auto key=unhex("000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",32);
    auto plain=unhex("00112233445566778899aabbccddeeff",16);
    AES(key.data()).encrypt(plain.data(),cipher);
    bool ok=hex(hash,32)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        &&hex(cipher,16)=="8ea2b7ca516745bfeafc49904b496089";
    std::cout<<(ok?"PASS":"FAIL")<<": SHA-256 abc and AES-256 known-answer self-check\n";
    return ok?0:1;
}
static int execute(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="--self-test") return selftest();
    std::cout<<"\n---------> BitCracker: BitLocker password cracking tool <---------\n";
    std::string hashpath,dictpath; size_t batch=60000; bool probe=false;
    option options[]={{"probe",no_argument,nullptr,1000},{nullptr,0,nullptr,0}};
    int opt;
    while ((opt=getopt_long(argc,argv,"f:d:b:h",options,nullptr))!=-1) {
        switch(opt) {
        case 'f': hashpath=optarg; break;
        case 'd': dictpath=optarg; break;
        case 'b': {
            char* end=nullptr; errno=0; long n=std::strtol(optarg,&end,10);
            if (errno || !end || *end || n<=0 || n>INT_MAX) throw std::runtime_error("Invalid batch size");
            batch=size_t(n); break;
        }
        case 1000: probe=true; break;
        case 'h': usage(argv[0]); return 1;
        default: return 1;
        }
    }
    if (optind!=argc || hashpath.empty() || dictpath.empty()) { usage(argv[0]); return 1; }
    if (hashpath.size()>=2048 || dictpath.size()>=2048) throw std::runtime_error("Input path too long");
    std::cout<<"\n\n==================================\nRetrieving Info\n==================================\n\n";
    Input in=parse(hashpath);
    FILE* fp=dictpath=="-"?stdin:std::fopen(dictpath.c_str(),"r");
    if (!fp) throw std::runtime_error("Can't open dictionary file "+dictpath);
    std::vector<uint32_t> pre(size_t(1048576)*64);
    auto start=Clock::now(); schedules(in.salt.data(),pre);
    std::cout<<"kernel time (w_block) : "<<seconds(start)*1e6<<" us\n\n";
    std::cout<<"================================================\n                  Attack\n================================================\n"
             <<"Type of attack: User Password\nPsw per thread: 1\nmax_num_pswd_per_read: "<<batch
             <<"\nDictionary: "<<(fp==stdin?"standard input":dictpath)<<"\nMAC Comparison (-m): Yes\n\n";
    uint64_t total=0; unsigned iter=0; double time=0; std::string matched; bool found=false,warned=false;
    while (true) {
        std::vector<std::string> candidates; char line[64];
        while (candidates.size()<batch && std::fgets(line,sizeof(line),fp)) {
            // Preserve CUDA fgets(64) and strlen-1 byte semantics, including CRLF
            // and unterminated last-line behavior. Zero initialize hash padding in derive.
            size_t length=std::strlen(line); if (length==0) continue; --length;
            if (length<8 || length>55 || line[0]=='\n') {
                if (!warned) { std::fprintf(stderr,"WARNING: During USER PASSWORD attack, only passwords between 8 and 55 character are considered. Passwords like %s will be ignored.\n",line); warned=true; }
                continue;
            }
            candidates.emplace_back(line,length);
        }
        if (candidates.empty()) break;
        std::cout<<"\nIter: "<<++iter<<", num passwords read: "<<candidates.size()<<std::endl;
        struct Probe { uint8_t key[32],plain[44],tag[16]; bool ok; };
        std::vector<Probe> results(probe?candidates.size():0);
        start=Clock::now();
        // Evaluate every candidate in the batch just as one CUDA kernel does.
        // Report the first authenticating candidate instead of CUDA's broken count/index.
        for (size_t first=0; first<candidates.size(); first+=8) {
            uint8_t keys[8][32];
            const size_t count=std::min(size_t(8),candidates.size()-first);
            if (count==8)
                derive_group8(candidates.data()+first,pre.data(),keys);
            else
                for (size_t lane=0; lane<count; ++lane)
                    derive(candidates[first+lane],pre,keys[lane]);
            for (size_t lane=0; lane<count; ++lane) {
                const size_t i=first+lane;
                uint8_t plain[44],tag[16];
                bool ok=authenticate(keys[lane],in.nonce.data(),in.vmk.data(),
                                     in.mac.data(),plain,tag);
                if (ok && !found) { matched=candidates[i]; found=true; }
                if (probe) {
                    std::memcpy(results[i].key,keys[lane],32);
                    std::memcpy(results[i].plain,plain,44);
                    std::memcpy(results[i].tag,tag,16); results[i].ok=ok;
                }
            }
        }
        time+=seconds(start);
        for (size_t i=0; i<results.size(); ++i)
            std::cout<<"PROBE "<<total+i<<" "<<hex(results[i].key,32)<<" "<<hex(results[i].plain,44)<<" "<<hex(results[i].tag,16)<<" "<<results[i].ok<<"\n";
        total+=candidates.size();
        if (found || std::feof(fp)) break;
    }
    bool readerror=std::ferror(fp); if (fp!=stdin) std::fclose(fp);
    if (readerror) throw std::runtime_error("Dictionary read failed");
    std::cout<<"Total kernel time (decrypt_vmk_with_mac): "<<time<<" s\n\n"
             <<"================================================\nBitcracker attack completed\nTotal passwords evaluated: "<<total<<"\n";
    if (found) std::cout<<"Password found: "<<matched<<"\n";
    else std::cout<<"Password not found!\n";
    std::cout<<"================================================\n";
    return 0;
}
int main(int argc,char** argv) {
    try { return execute(argc,argv); }
    catch (const std::exception& e) { std::cerr<<"ERROR: "<<e.what()<<"\n"; return 1; }
}
