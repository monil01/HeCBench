// Sequential reference derived from Gerbil 1.12's mathematical counting contract.
// Copyright (c) 2016 Marius Erbert, Steffen Rechner (see LICENSE).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/sysinfo.h>
#include <sys/resource.h>
#include <unistd.h>
#include <zlib.h>

// libbz2's public high-level C ABI uses an opaque void BZFILE. Keeping these
// declarations local allows use of the installed runtime without a dev header.
extern "C" {
void* BZ2_bzopen(const char*, const char*);
int BZ2_bzread(void*, void*, int);
const char* BZ2_bzerror(void*, int*);
void BZ2_bzclose(void*);
}
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
static constexpr size_t BLOCK = 32768;
static void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
static bool same_path(const fs::path& a,const fs::path& b) {
    if(fs::weakly_canonical(a)==fs::weakly_canonical(b)) return true;
    return fs::exists(a) && fs::exists(b) && fs::equivalent(a,b);
}
static std::string input_type(fs::path path) {
    if(path.extension()==".gz" || path.extension()==".bz2") path=path.stem();
    return path.extension().string();
}
struct Options {
    unsigned k=28, m=0, files=512, threshold=3, threads=8, phase=0;
    uint64_t memory=4096;
    bool norm=true, verbose=false, histogram=false, leave=false, gpu=false;
    std::string format="gerbil", input, temp, output;
};
static uint64_t number(const std::string& s) {
    require(!s.empty() && s.find_first_not_of("0123456789")==std::string::npos,
            "invalid integer: " + s);
    size_t n=0;
    uint64_t v=std::stoull(s, &n);
    require(n==s.size(), "invalid integer");
    return v;
}
static unsigned small_number(const std::string& s) {
    uint64_t v=number(s);
    require(v<=std::numeric_limits<unsigned>::max(), "integer out of range");
    return unsigned(v);
}
static void help() {
    std::cout << "Gerbil version 1.12 (serial)\n"
        "usage: gerbil [<option>|<flag>]* <input> <temp> <output>\n"
        "  -k <size>          k-mer length, 8..135 (default 28)\n"
        "  -m <size>          minimizer length, 5..9 (default auto)\n"
        "  -e <size>(M|G)B    memory budget (default system memory minus 1 GB)\n"
        "  -f <number>        temporary bins, 2..4096 (default 512)\n"
        "  -t <number>        source thread parameter, 4..128; execution is serial\n"
        "  -l <count>         minimum count (default 3)\n"
        "  -d                disable reverse-complement normalization\n"
        "  -i                verbose output\n"
        "  -g                accept GPU flag; use the serial CPU reference\n"
        "  -o gerbil|fasta|none\n"
        "  -x 1              phase one only: <input> <temp>\n"
        "  -x 2              phase two only: <temp> <output>\n"
        "  -x b              leave binStatFile.txt\n"
        "  -x h              write histogram.csv in temp prefix\n"
        "  -v                version\n  -s                system check\n  -h                help\n"
        "<temp> is the source's literal filename prefix; use a trailing / for a directory.\n";
}
static uint64_t peak_memory_mb() {
    struct rusage usage{};
    require(getrusage(RUSAGE_SELF,&usage)==0,"memory usage query failed");
    return uint64_t(usage.ru_maxrss)/1024; // Linux reports peak RSS in KiB.
}
static Options parse(int argc, char** argv) {
    Options o;
    struct sysinfo info{};
    if (sysinfo(&info)==0) {
        uint64_t mb=uint64_t(info.totalram)*info.mem_unit/(1024*1024);
        o.memory=mb>1024 ? mb-1024 : 0;
    }
    int i=1;
    for (; i<argc && argv[i][0]=='-'; ++i) {
        std::string flag=argv[i];
        require(flag.size()==2, "unknown option: "+flag);
        char c=flag[1];
        std::string v;
        if (std::strchr("kmflteox",c)) {
            require(i+1<argc,"missing value for "+flag);
            v=argv[++i];
        }
        switch(c) {
        case 'k': o.k=small_number(v); break;
        case 'm': o.m=small_number(v); break;
        case 'f': o.files=small_number(v); break;
        case 'l': o.threshold=small_number(v); break;
        case 't': o.threads=small_number(v); break;
        case 'e': {
            if (!v.empty() && v.back()=='B') v.pop_back();
            require(v.size()>1 && (v.back()=='M' || v.back()=='G'), "invalid value for parameter -e");
            char unit=v.back(); v.pop_back();
            uint64_t n=number(v);
            require(n && n<=uint64_t(1024)*1024*1024, "memory out of range");
            o.memory=n*(unit=='G'?1024:1); break;
        }
        case 'd': o.norm=false; break;
        case 'i': o.verbose=true; break;
        case 'g': o.gpu=true; break;
        case 'o': o.format=(v=="fasta" || v=="none")?v:"gerbil"; break;
        case 'x':
            if (v=="1" || v=="2") o.phase=unsigned(v[0]-'0');
            else if(v=="b") o.leave=true;
            else if(v=="h") o.histogram=true;
            else throw std::runtime_error("unknown phase mode");
            break;
        case 'h': help(); std::exit(0);
        case 'v': std::cout << "1.12\n"; std::exit(0);
        case 's':
            std::cout << "check System...\nsupports lockfree\n";
            std::printf("\tuint64 : %s\n\tuint32 : %s\n\tuint16 : %s\n\tuint8  : %s\n",
                        __atomic_always_lock_free(8,0)?"yes":"no",
                        __atomic_always_lock_free(4,0)?"yes":"no",
                        __atomic_always_lock_free(2,0)?"yes":"no",
                        __atomic_always_lock_free(1,0)?"yes":"no");
            std::printf("supported threads: %ld\n",sysconf(_SC_NPROCESSORS_ONLN));
            if(sysinfo(&info)==0) {
                std::printf("total-ram: %2.3f GB\n",double(info.totalram)*info.mem_unit/(1ULL<<30));
                std::printf("free-ram: %2.3f GB\n",double(info.freeram)*info.mem_unit/(1ULL<<30));
            }
            std::exit(0);
        default: throw std::runtime_error("unknown option: "+flag);
        }
    }
    if(!o.k) o.k=28;
    if(!o.files) o.files=512;
    if(!o.threshold) o.threshold=3;
    if(!o.threads) o.threads=8;
    if(o.threads<4) o.threads=4; // source's autocomplete rule
    if(!o.m) {
        unsigned x=o.files;
        while(x) { x>>=2; ++o.m; }
        if(o.m<9) ++o.m;
        if(o.m<9) ++o.m;
        o.m=std::max(5u,o.m);
    }
    require(argc-i==(o.phase?2:3), "missing or extra parameters (-h for help)");
    if(o.phase!=2) o.input=argv[i++];
    o.temp=argv[i++];
    if(o.phase!=1) o.output=argv[i++];
    require(o.k>=8 && o.k<=135, "k must be in 8..135 (source config limit)");
    require(o.m>=5 && o.m<=9 && o.m<=o.k, "m must be in 5..9 and <= k");
    require(o.files>=2 && o.files<=4096 && o.files<=(4u<<(2*o.m)), "invalid bin count");
    require(o.threshold>=1 && o.threshold<=(1u<<30), "invalid count threshold");
    require(o.memory>=512 && o.memory<=uint64_t(1024)*1024*1024, "memory must be in 512..1073741824 MB");
    require(o.threads<=128, "thread parameter must be <=128");
    require(!o.temp.empty(), "empty temporary prefix");
    return o;
}
static int base(unsigned char c) {
    switch(c) {
    case 'A': case 'a': return 0;
    case 'C': case 'c': return 1;
    case 'G': case 'g': return 2;
    case 'T': case 't': return 3;
    default: return -1; // N, n, '.', E and invalid characters break a k-mer
    }
}
struct LineReader {
    FILE* plain=nullptr;
    gzFile gz=nullptr;
    void* bz=nullptr;
    std::array<char,65536> buf{};
    size_t pos=0, end=0;
    bool done=false;
    explicit LineReader(const std::string& path) {
        if(fs::path(path).extension()==".gz") gz=gzopen(path.c_str(),"rb");
        else if(fs::path(path).extension()==".bz2") bz=BZ2_bzopen(path.c_str(),"rb");
        else plain=std::fopen(path.c_str(),"rb");
        require(plain || gz || bz, "unable to open input: "+path);
    }
    ~LineReader() {
        if(plain) std::fclose(plain);
        if(gz) gzclose(gz);
        if(bz) BZ2_bzclose(bz);
    }
    int get() {
        if(pos==end) {
            if(done) return EOF;
            int n=0;
            if(gz) {
                n=gzread(gz,buf.data(),buf.size());
                int err=0; const char* msg=gzerror(gz,&err);
                require(n>=0 && (err==Z_OK || err==Z_STREAM_END), std::string("gzip input error: ")+msg);
            } else if(bz) {
                n=BZ2_bzread(bz,buf.data(),int(buf.size()));
                int err=0; const char* msg=BZ2_bzerror(bz,&err);
                require(n>=0 && (err==0 || err==4),std::string("bzip2 input error: ")+msg);
                if(err==4) done=true;
            } else {
                n=int(std::fread(buf.data(),1,buf.size(),plain));
                require(!std::ferror(plain), "input read error");
            }
            pos=0; end=size_t(n);
            if(!n) { done=true; return EOF; }
        }
        return static_cast<unsigned char>(buf[pos++]);
    }
    bool line(std::string& s) {
        s.clear(); int c;
        while((c=get())!=EOF) {
            if(c=='\n') return true;
            if(c=='\r') {
                c=get();
                if(c!=EOF && c!='\n') --pos;
                return true;
            }
            require(c!=0,"NUL in sequence input");
            s.push_back(char(c));
        }
        return !s.empty();
    }
};
struct Bin {
    std::array<unsigned char,BLOCK> data{};
    size_t used=0;
    uint64_t smers=0, kmers=0, unique=0, size=0, filled=0, runs=0;
    FILE* file=nullptr;
};
struct Rank { uint32_t score, value; };
static uint32_t reverse_m(uint32_t v, unsigned m) {
    uint32_t r=0;
    for(unsigned i=0;i<m;++i) { r=(r<<2)|((~v)&3); v>>=2; }
    return r;
}
static bool allowed(uint32_t v, unsigned m) {
    if(v>reverse_m(v,m)) return false;
    if(v==(0xaaaaaaaau>>(2*(18-m))) || v==(0x55555555u>>(2*(18-m)))) return false;
    for(unsigned j=0;j<m-3;++j) { if((v&15)==0) return false; v>>=2; }
    return (v&15)!=0 && v!=0 && v!=4;
}
struct PhaseOne {
    const Options& o;
    std::vector<Bin> bins;
    std::vector<unsigned> ranks, destinations;
    uint64_t reads=0, bases=0, bytes=0, blocks=0;
    explicit PhaseOne(const Options& options):o(options),bins(o.files) {
        // Refuse to overwrite any pre-existing intermediate file.
        require(!fs::exists(o.temp+"binStatFile.txt"), "temporary statistics already exist");
        for(unsigned i=0;i<o.files;++i)
            require(!fs::exists(o.temp+"temp"+std::to_string(i)+".bin"), "temporary bin already exists");
        unsigned n=1u<<(2*o.m);
        ranks.resize(n); destinations.resize(n);
        std::vector<Rank> order(n);
        for(unsigned i=0;i<n;++i) order[i]={allowed(i,o.m)?i:UINT32_MAX,i};
        std::sort(order.begin(),order.end(),[](const Rank& a,const Rank& b) {
            return a.score!=b.score ? a.score<b.score : a.value<b.value;
        });
        unsigned twice=2*o.files, usable=n-n%twice, p=usable/twice;
        for(unsigned rank=0;rank<n;++rank) {
            unsigned v=order[rank].value; ranks[v]=rank;
            if(rank<usable) {
                unsigned d=rank/twice;
                int x=int((rank+d*twice/p)%twice)-int(o.files);
                destinations[v]=unsigned(x<0?-x-1:x);
            } else destinations[v]=o.files-1-rank%o.files;
        }
        for(unsigned i=0;i<o.files;++i) {
            bins[i].file=std::fopen((o.temp+"temp"+std::to_string(i)+".bin").c_str(),"wbx");
            require(bins[i].file,"unable to create temporary bin");
        }
    }
    ~PhaseOne() { for(Bin& b:bins) if(b.file) std::fclose(b.file); }
    void flush(unsigned id) {
        Bin& b=bins[id]; if(!b.used) return;
        b.data[b.used]=0;
        require(std::fwrite(b.data.data(),1,BLOCK,b.file)==BLOCK,"temporary bin write failed");
        b.size+=BLOCK; b.filled+=b.used+1;
        b.used=0; b.data.fill(0);
    }
    void save(unsigned id,const std::vector<unsigned char>& seq,size_t start,size_t length) {
        Bin& b=bins[id];
        size_t need=(length<128?1:2)+(length+3)/4;
        if(b.used+need+1>BLOCK) flush(id);
        require(length<32768,"super-mer too long");
        if(length<128) b.data[b.used++]=static_cast<unsigned char>(length);
        else {
            b.data[b.used++]=static_cast<unsigned char>(0x80|(length>>8));
            b.data[b.used++]=static_cast<unsigned char>(length);
        }
        for(size_t j=0;j<length;j+=4) {
            unsigned char byte=0;
            for(size_t x=0;x<4 && j+x<length;++x) byte|=seq[start+j+x]<<(6-2*x);
            b.data[b.used++]=byte;
        }
        ++b.smers; b.kmers+=length-o.k+1;
    }
    void sequence(const std::string& s) {
        ++reads;
        std::vector<unsigned char> seq;
        seq.reserve(s.size());
        for(unsigned char c:s) { int v=base(c); seq.push_back(v<0?4:v); if(v>=0) ++bases; }
        // A monotone queue selects the best ranked m-mer in each k-mer.
        // Adjacent k-mers in the same bin share their k-1 overlapping bases.
        std::deque<size_t> q;
        std::vector<unsigned> values(s.size(),UINT32_MAX), ids(s.size(),0);
        uint32_t f=0,r=0, mask=(1u<<(2*o.m))-1;
        size_t valid=0, start=0, last=0;
        unsigned bin=0;
        bool active=false;
        for(size_t j=0;j<seq.size();++j) {
            if(seq[j]>3) {
                if(active) save(bin,seq,start,last-start+o.k);
                active=false; valid=0; f=r=0; q.clear(); continue;
            }
            ++valid;
            f=((f<<2)|seq[j])&mask;
            r=(r>>2)|((3u-seq[j])<<(2*(o.m-1)));
            if(valid<o.m) continue;
            unsigned v=o.norm?std::min(f,r):f;
            values[j]=ranks[v]; ids[j]=destinations[v];
            while(!q.empty() && values[q.back()]>=values[j]) q.pop_back();
            q.push_back(j);
            while(!q.empty() && j-q.front()>o.k-o.m) q.pop_front();
            if(valid<o.k) continue;
            unsigned next=ids[q.front()];
            size_t kstart=j+1-o.k;
            if(active && (next!=bin || kstart-start>=513)) {
                save(bin,seq,start,last-start+o.k); active=false;
            }
            if(!active) { start=kstart; bin=next; active=true; }
            last=kstart;
        }
        if(active) save(bin,seq,start,last-start+o.k);
    }
    void input(const fs::path& path) {
        std::string type=input_type(path);
        if(o.phase!=1 && o.format!="none")
            require(!same_path(path,o.output),"output would overwrite an input file");
        require(type==".fq" || type==".fastq" || type==".fa" || type==".fasta" || type==".ml",
                "unsupported input extension: "+type);
        uint64_t size=fs::file_size(path); bytes+=size; blocks+=(size+65535)/65536;
        if(o.verbose) std::cout << "Thread[0]: read file '" << path.filename().string() << "' (" << size/(1024*1024) << " MB)...\n";
        LineReader in(path.string()); std::string line,s;
        if(type==".ml") { while(in.line(line)) sequence(line); return; }
        if(type==".fa" || type==".fasta") {
            bool seen=false;
            while(in.line(line)) {
                if(!line.empty() && line[0]=='>') {
                    if(seen) sequence(s);
                    s.clear(); seen=true;
                } else {
                    require(seen || line.empty(),"FASTA sequence before header");
                    s+=line;
                }
            }
            if(seen) sequence(s);
        } else {
            while(in.line(line)) {
                require(!line.empty() && line[0]=='@',"invalid FASTQ header");
                s.clear(); bool plus=false;
                while(in.line(line)) {
                    if(!line.empty() && line[0]=='+') { plus=true; break; }
                    s+=line;
                }
                require(plus,"truncated FASTQ sequence");
                size_t quality=0;
                do {
                    require(in.line(line),"truncated FASTQ quality");
                    quality+=line.size();
                } while(quality<s.size());
                require(quality==s.size(),"FASTQ sequence/quality lengths differ");
                sequence(s);
            }
        }
    }
    void run() {
        std::vector<fs::path> paths;
        if(fs::is_directory(o.input)) {
            for(const auto& item:fs::directory_iterator(o.input)) if(item.is_regular_file()) paths.push_back(item.path());
            std::sort(paths.begin(),paths.end());
        } else if(fs::path(o.input).extension()==".txt") {
            std::ifstream list(o.input); require(bool(list),"unable to open input list");
            std::string line;
            while(std::getline(list,line)) { if(!line.empty() && line.back()=='\r') line.pop_back(); paths.emplace_back(line); }
        } else paths.emplace_back(o.input);
        require(!paths.empty(),"missing input files");
        std::string type=input_type(paths[0]);
        // Source accepts aliases (.fa/.fasta, .fq/.fastq) but not mixed types.
        if(type==".fa") type=".fasta";
        if(type==".fq") type=".fastq";
        for(const auto& path:paths) {
            std::string other=input_type(path);
            if(other==".fa") other=".fasta";
            if(other==".fq") other=".fastq";
            require(other==type,"files are of different types");
        }
        for(const auto& path:paths) input(path);
        for(unsigned i=0;i<o.files;++i) { flush(i); require(std::fclose(bins[i].file)==0,"bin close failed"); bins[i].file=nullptr; }
    }
};
static void statistics(const Options& o,const std::vector<Bin>& bins) {
    std::ofstream out(o.temp+"binStatFile.txt"); require(bool(out),"statistics open failed");
    for(size_t i=0;i<bins.size();++i) {
        const Bin& b=bins[i];
        out << i << '\t' << b.smers << '\t' << b.kmers << '\t' << b.unique << '\t'
            << b.size << '\t' << b.filled << '\t' << b.runs << '\n';
    }
    out.close(); require(bool(out),"statistics write failed");
}
// Fixed byte representation supports the entire source k range without templates.
struct Key { unsigned char bytes[34]{}; };
static bool less_key(const Key& a,const Key& b) { return std::memcmp(a.bytes,b.bytes,34)<0; }
static bool equal_key(const Key& a,const Key& b) { return std::memcmp(a.bytes,b.bytes,34)==0; }
static Key key_at(const std::vector<unsigned char>& seq,size_t start,const Options& o) {
    Key f{},r{};
    for(unsigned i=0;i<o.k;++i) {
        f.bytes[i/4]|=seq[start+i]<<(6-2*(i%4));
        r.bytes[i/4]|=(3-seq[start+o.k-1-i])<<(6-2*(i%4));
    }
    return o.norm && less_key(r,f)?r:f;
}
struct Record { Key key; uint32_t count=0; };
static void write_record(FILE* f,const Record& r) {
    require(std::fwrite(r.key.bytes,1,34,f)==34 && std::fwrite(&r.count,4,1,f)==1,"sort run write failed");
}
static bool read_record(FILE* f,Record& r) {
    size_t n=std::fread(r.key.bytes,1,34,f);
    if(!n) { require(!std::ferror(f),"sort run read failed"); return false; }
    require(n==34 && std::fread(&r.count,4,1,f)==1,"truncated sort run"); return true;
}
static uint32_t add_count(uint32_t a,uint32_t b) {
    require(uint64_t(a)+b<=UINT32_MAX,"k-mer counter overflow (source uses uint32_t)"); return a+b;
}
struct Scratch {
    std::string path;
    explicit Scratch(const Options& o) {
        std::string pattern=o.temp+"serial-sort-XXXXXX";
        std::vector<char> name(pattern.begin(),pattern.end()); name.push_back(0);
        char* p=mkdtemp(name.data()); require(p,"unable to create owned sort directory"); path=p;
    }
    ~Scratch() { std::error_code e; fs::remove_all(path,e); }
};
static void merge(const std::string& left,const std::string& right,const std::string& dest) {
    FILE* a=std::fopen(left.c_str(),"rb"); FILE* b=std::fopen(right.c_str(),"rb");
    FILE* c=std::fopen(dest.c_str(),"wbx"); require(a && b && c,"merge open failed");
    Record x,y; bool ax=read_record(a,x), by=read_record(b,y);
    while(ax || by) {
        if(ax && by && equal_key(x.key,y.key)) {
            x.count=add_count(x.count,y.count); write_record(c,x); ax=read_record(a,x); by=read_record(b,y);
        } else if(ax && (!by || less_key(x.key,y.key))) { write_record(c,x); ax=read_record(a,x); }
        else { write_record(c,y); by=read_record(b,y); }
    }
    std::fclose(a); std::fclose(b); require(std::fclose(c)==0,"merge close failed");
    fs::remove(left); fs::remove(right);
}
struct PhaseTwo {
    const Options& o;
    std::vector<Bin>& bins;
    uint64_t total=0, unique=0, below=0, output_bytes=0;
    std::array<uint64_t,512> histogram{};
    FILE* output=nullptr;
    PhaseTwo(const Options& options,std::vector<Bin>& b):o(options),bins(b) {}
    ~PhaseTwo() { if(output) std::fclose(output); }
    void emit(const Record& record,unsigned id) {
        uint32_t count=record.count; require(count!=0,"zero count in sort run");
        total+=count; ++unique; ++bins[id].unique;
        ++histogram[count<512?count:0];
        if(count<o.threshold) { ++below; return; }
        if(!output) return;
        if(o.format=="fasta") {
            std::string sequence(o.k,'A');
            for(unsigned i=0;i<o.k;++i) sequence[i]="ACGT"[(record.key.bytes[i/4]>>(6-2*(i%4)))&3];
            require(std::fprintf(output,">%u\n%s\n",count,sequence.c_str())>0,"FASTA output write failed");
        } else {
            unsigned char first=count<255?count:255;
            require(std::fwrite(&first,1,1,output)==1,"output count write failed");
            if(count>=255) {
                unsigned char wide[4];
                for(unsigned j=0;j<4;++j) wide[j]=static_cast<unsigned char>(count>>(8*j));
                require(std::fwrite(wide,1,4,output)==4,"output count write failed");
            }
            require(std::fwrite(record.key.bytes,1,(o.k+3)/4,output)==(o.k+3)/4,"output key write failed");
        }
    }
    void bin(unsigned id,const Scratch& scratch,size_t capacity) {
        std::vector<Key> keys; keys.reserve(capacity);
        std::vector<std::string> runs;
        unsigned next=0;
        auto spill=[&]() {
            if(keys.empty()) return;
            std::sort(keys.begin(),keys.end(),less_key);
            std::string path=scratch.path+"/run"+std::to_string(next++);
            FILE* f=std::fopen(path.c_str(),"wbx"); require(f,"sort run open failed");
            Record r{keys[0],1};
            for(size_t j=1;j<keys.size();++j) {
                if(equal_key(keys[j],r.key)) r.count=add_count(r.count,1);
                else { write_record(f,r); r={keys[j],1}; }
            }
            write_record(f,r); require(std::fclose(f)==0,"sort run close failed");
            runs.push_back(path); keys.clear();
        };
        std::string path=o.temp+"temp"+std::to_string(id)+".bin";
        FILE* f=std::fopen(path.c_str(),"rb"); require(f,"missing temporary bin: "+path);
        std::array<unsigned char,BLOCK> block{};
        uint64_t observed=0, smers=0, read_bytes=0;
        size_t n;
        while((n=std::fread(block.data(),1,BLOCK,f))) {
            require(n==BLOCK,"truncated super-bundle"); read_bytes+=n;
            size_t at=0;
            while(at<BLOCK && block[at]) {
                unsigned length=block[at++];
                if(length>=128) { require(at<BLOCK,"bad length header"); length=((length&127)<<8)|block[at++]; }
                size_t bytes=(length+3)/4;
                require(length>=o.k && at+bytes<BLOCK,"invalid super-mer");
                std::vector<unsigned char> seq(length);
                for(unsigned j=0;j<length;++j) seq[j]=(block[at+j/4]>>(6-2*(j%4)))&3;
                for(size_t j=0;j+o.k<=length;++j) {
                    keys.push_back(key_at(seq,j,o)); ++observed;
                    if(keys.size()==capacity) spill();
                }
                ++smers; at+=bytes;
            }
            require(at<BLOCK,"missing super-bundle terminator");
        }
        require(!std::ferror(f),"temporary bin read failed"); std::fclose(f);
        require(read_bytes==bins[id].size && observed==bins[id].kmers && smers==bins[id].smers,
                "bin statistics mismatch");
        if(runs.empty()) {
            std::sort(keys.begin(),keys.end(),less_key);
            if(!keys.empty()) {
                Record r{keys[0],1};
                for(size_t j=1;j<keys.size();++j) {
                    if(equal_key(keys[j],r.key)) r.count=add_count(r.count,1);
                    else { emit(r,id); r={keys[j],1}; }
                }
                emit(r,id);
            }
        } else {
            spill();
            while(runs.size()>1) {
                std::vector<std::string> merged;
                for(size_t j=0;j<runs.size();j+=2) {
                    if(j+1==runs.size()) merged.push_back(runs[j]);
                    else {
                        std::string dest=scratch.path+"/run"+std::to_string(next++);
                        merge(runs[j],runs[j+1],dest); merged.push_back(dest);
                    }
                }
                runs.swap(merged);
            }
            FILE* result=std::fopen(runs[0].c_str(),"rb"); require(result,"merged result open failed");
            Record r; while(read_record(result,r)) emit(r,id);
            std::fclose(result); fs::remove(runs[0]);
        }
        bins[id].runs=1;
        fs::remove(path);
    }
    void run() {
        Scratch scratch(o);
        uint64_t bytes=std::min<uint64_t>(64ULL<<20,(o.memory<<20)/2);
        // A test-only environment override exercises external merging on small fixtures.
        if(const char* limit=std::getenv("GERBIL_SERIAL_SORT_BYTES")) bytes=std::min(bytes,number(limit));
        require(bytes>=sizeof(Key),"sort buffer too small");
        if(o.format!="none") { output=std::fopen(o.output.c_str(),"wb"); require(output,"output open failed"); }
        uint64_t expected=0;
        for(unsigned i=0;i<o.files;++i) {
            expected+=bins[i].kmers;
            if(bins[i].size) std::putchar('*');
            bin(i,scratch,size_t(bytes/sizeof(Key)));
        }
        std::putchar('\n');
        require(total==expected,"count conservation self-check failed");
        if(output) {
            long pos=std::ftell(output); require(pos>=0,"output size failed"); output_bytes=uint64_t(pos);
            require(std::fclose(output)==0,"output close failed"); output=nullptr;
        }
    }
    void save_histogram() {
        std::ofstream h(o.temp+"histogram.csv"); require(bool(h),"histogram open failed");
        h << "counter; number of uk-mers\n";
        for(unsigned i=1;i<512;++i) h << "  " << i << "; " << histogram[i] << '\n';
        h << ">=512; " << histogram[0] << '\n';
        h.close(); require(bool(h),"histogram write failed");
    }
};
int main(int argc,char** argv) {
    try {
        Options o=parse(argc,argv);
        if(o.phase!=2) {
            require(fs::exists(o.input),"input path does not exist: "+o.input);
            if(o.phase!=1 && o.format!="none")
                require(!same_path(o.input,o.output),
                        "output would overwrite the input");
        }
        if(o.phase!=1 && o.format!="none") {
            fs::path output=o.output;
            require(!same_path(output,o.temp+"binStatFile.txt"),"output aliases bin statistics");
            if(o.histogram) require(!same_path(output,o.temp+"histogram.csv"),"output aliases histogram");
            for(unsigned i=0;i<o.files;++i)
                require(!same_path(output,o.temp+"temp"+std::to_string(i)+".bin"),"output aliases a temporary bin");
        }
        if(o.gpu) std::cerr << "Gerbil serial: -g accepted; using one CPU execution thread.\n";
        if(o.verbose) {
            std::printf("______________________________________________\nGerbil version 1.12\n================= PARAMETERS =================\n");
            std::printf("size of k-mers          : %5u\nsize of minimizers      : %5u\nthreshold min           : %5u\n",o.k,o.m,o.threshold);
            std::printf("normalized kmers        : %s\nnumber of temp-files    : %5u\n",o.norm?" true":"false",o.files);
            std::printf("total number of threads : %5u\nnumber of splitters     : %5u\nnumber of hashers       : %5u\n",1u,1u,1u);
            std::printf("input                   :       %s\ntemp                    :       %s\noutput                  :       %s\n",o.input.c_str(),o.temp.c_str(),o.output.c_str());
            std::printf("size of memory          : %5llu MB\nnumber of gpu's         :     0\n---------------------------------------------\n",static_cast<unsigned long long>(o.memory));
        }
        std::vector<Bin> bins; double time1=0,time2=0;
        if(o.phase!=2) {
            auto start=Clock::now();
            PhaseOne first(o); first.run(); bins=std::move(first.bins); statistics(o,bins);
            time1=std::chrono::duration<double>(Clock::now()-start).count();
            if(o.verbose) {
                uint64_t smers=0,kmers=0,size=0,filled=0;
                for(const Bin& b:bins) { smers+=b.smers; kmers+=b.kmers; size+=b.size; filled+=b.filled; }
                std::cout << "================== STAGE 1 ==================\n"
                    << "total bytes read       : " << first.bytes << " B\n"
                    << "total blocks read      : " << first.blocks << '\n'
                    << "number of reads        : " << first.reads << '\n'
                    << "number of bases        : " << first.bases << '\n'
                    << "number of superbundles : " << size/BLOCK << '\n'
                    << "size of temp file      : " << double(size)/(1<<20) << " MB (" << double(filled)/(1<<20) << " MB)\n"
                    << "number of s-mers       : " << smers << '\n'
                    << "number of k-mers       : " << kmers << '\n'
                    << "memory usage           : " << peak_memory_mb() << " MB (peak RSS)\n"
                    << "---------------------------------------------\n";
            }
        } else {
            bins.resize(o.files);
            std::ifstream stat(o.temp+"binStatFile.txt"); require(bool(stat),"missing binStatFile.txt");
            for(unsigned i=0;i<o.files;++i) {
                unsigned id; Bin& b=bins[i];
                require(bool(stat>>id>>b.smers>>b.kmers>>b.unique>>b.size>>b.filled>>b.runs) && id==i,"corrupt bin statistics");
                b.unique=0;
            }
            std::string extra; require(!(stat>>extra),"extra bin statistics rows");
        }
        if(o.phase!=1) {
            auto start=Clock::now(); PhaseTwo second(o,bins); second.run();
            time2=std::chrono::duration<double>(Clock::now()-start).count();
            statistics(o,bins);
            if(o.histogram) second.save_histogram();
            if(!o.leave) fs::remove(o.temp+"binStatFile.txt");
            if(o.verbose) {
                std::cout << "================== STAGE 2 ==================\n"
                    << "kmers (CPU)     : " << second.total << "\nkmers (GPU)     : 0\n"
                    << "ukmers (CPU)    : " << second.unique << "\nukmers (GPU)    : 0\n"
                    << "below th (CPU)  : " << second.below << "\nbelow th (GPU)  : 0\n"
                    << "size of output  : " << double(second.output_bytes)/(1<<20) << " MB\n"
                    << "memory usage    : " << peak_memory_mb() << " MB (peak RSS)\n"
                    << "---------------------------------------------\n";
                std::printf("===================================================\n================== S U M M A R Y ==================\n===================================================\n");
                std::printf("time (real) for stage1    :  %.6f s\ntime (real) for stage2    :  %.6f s\ntime (real) total (1 + 2) :  %.6f s\n",time1,time2,time1+time2);
            }
        }
        return 0;
    } catch(const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n'; return 1;
    }
}
