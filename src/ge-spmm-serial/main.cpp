// Serial translation of GE-SpMM. Copyright (c) 2020 Guyue Huang.
// Distributed under the MIT license; see LICENSE.
#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Edge { int row, col; };
struct Matrix {
    int nrows, ncols;
    std::vector<Edge> edges;
    std::vector<int> offsets, columns;
};

static Matrix read_matrix(const char* path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error(std::string("File ") + path + " not found");
    std::string line, banner, object, format, type, storage;
    std::getline(file,line);
    std::istringstream header(line);
    header >> banner >> object >> format >> type >> storage;
    for (std::string* p : {&object,&format,&type,&storage})
        for (char& c : *p) c=char(std::tolower(static_cast<unsigned char>(c)));
    if (banner!="%%MatrixMarket" || object!="matrix" || format!="coordinate" ||
        (type!="pattern" && type!="real" && type!="integer"))
        throw std::runtime_error("Could not process Matrix Market banner.");
    if (storage!="general" && storage!="symmetric" && storage!="skew-symmetric" && storage!="hermitian")
        throw std::runtime_error("Could not process Matrix Market banner.");
    do { if (!std::getline(file,line)) throw std::runtime_error("Missing matrix dimensions"); }
    while (line.empty() || line[0]=='%');
    Matrix a;
    int count;
    std::istringstream dimensions(line);
    if (!(dimensions>>a.nrows>>a.ncols>>count) || a.nrows<=0 || a.ncols<=0 || count<0 ||
        count>std::numeric_limits<int>::max()/2)
        throw std::runtime_error("Invalid matrix dimensions");
    const bool symmetric=storage=="symmetric";
    if (symmetric && a.nrows!=a.ncols) throw std::runtime_error("Symmetric matrix must be square");
    a.edges.reserve(size_t(count)*(symmetric?2:1));
    for (int i=0;i<count;++i) {
        int row,col;
        if (!(file>>row>>col) || row<1 || row>a.nrows || col<1 || col>a.ncols)
            throw std::runtime_error("Invalid matrix coordinate");
        if (type=="real") { float ignored; if (!(file>>ignored)) throw std::runtime_error("Missing matrix value"); }
        if (type=="integer") { int ignored; if (!(file>>ignored)) throw std::runtime_error("Missing matrix value"); }
        --row; --col;
        a.edges.push_back({row,col});
        if (symmetric && row!=col) a.edges.push_back({col,row});
    }
    std::sort(a.edges.begin(),a.edges.end(),[](const Edge& a,const Edge& b) {
        return a.row<b.row || (a.row==b.row && a.col<b.col);
    });
    if (symmetric) {
        // readMtx/makeSymmetric removes self loops and duplicate coordinates.
        // Implement that policy without the source's unsafe compaction loop.
        a.edges.erase(std::remove_if(a.edges.begin(),a.edges.end(),[](const Edge& e) {
            return e.row==e.col;
        }),a.edges.end());
        a.edges.erase(std::unique(a.edges.begin(),a.edges.end(),[](const Edge& a,const Edge& b) {
            return a.row==b.row && a.col==b.col;
        }),a.edges.end());
    }
    a.offsets.assign(size_t(a.nrows)+1,0);
    a.columns.reserve(a.edges.size());
    for (const Edge& e:a.edges) { ++a.offsets[e.row+1]; a.columns.push_back(e.col); }
    for (int i=0;i<a.nrows;++i) a.offsets[i+1]+=a.offsets[i];
    return a; // Sparse numerical values intentionally all one in main.cu.
}

static std::vector<float> initialize_dense(int ncols) {
    std::vector<float> b(size_t(ncols)*256);
    std::srand(123);
    for (float& value:b) value=float(std::rand()%100-50)/100;
    return b;
}

// Each GPU lane holds 1/2/4/8 accumulators spaced 32 features apart.
// These host feature tiles cover the same 32/64/128/256-wide intervals,
// maintaining increasing CSR-entry order for every FP32 output element.
static void spmm(int method, int tile_row, const Matrix& a,
                 const std::vector<float>& b, std::vector<float>& c) {
    const int width=32<<(method-1);
    for (int row_base=0;row_base<a.nrows;row_base+=tile_row)
        for (int row=row_base;row<std::min(a.nrows,row_base+tile_row);++row)
            for (int col_base=0;col_base<256;col_base+=width) {
                float accum[256]={};
                for (int p=a.offsets[row];p<a.offsets[row+1];++p) {
                    const size_t bp=size_t(a.columns[p])*256+col_base;
                    for (int k=0;k<width;++k) accum[k]+=1.f*b[bp+k];
                }
                for (int k=0;k<width;++k) c[size_t(row)*256+col_base+k]=accum[k];
            }
}

// Source scalar golden computation, output-by-output dot products. This
// is distinct from the tiled row-update computation above.
static std::vector<float> reference(const Matrix& a,const std::vector<float>& b) {
    std::vector<float> golden(size_t(a.nrows)*256);
    for (int row=0;row<a.nrows;++row)
        for (int col=0;col<256;++col) {
            float sum=0;
            for (int p=a.offsets[row];p<a.offsets[row+1];++p)
                sum+=1.f*b[size_t(a.columns[p])*256+col];
            golden[size_t(row)*256+col]=sum;
        }
    return golden;
}

int main(int argc,char** argv) {
    if (argc!=4) {
        std::printf("Usage: %s <matrix file> <tile row> <repeat>\n",argv[0]); return 1;
    }
    const int tile_row=std::atoi(argv[2]),repeat=std::atoi(argv[3]);
    if (tile_row<1 || tile_row>32 || repeat<1) {
        std::printf("Error: tile row must be in [1,32] and repeat must be positive\n"); return 1;
    }
    try {
        std::printf("reading data file ...\n");
        const Matrix a=read_matrix(argv[1]);
        std::printf("read file ok. N=%d nnz=%zu\n",a.nrows,a.edges.size());
        const auto b=initialize_dense(a.ncols);
        const auto golden=reference(a,b);
        std::vector<float> c(golden.size());
        bool ok=true;
        for (int method=1;method<=4;++method) {
            std::fill(c.begin(),c.end(),0); // Outside source timed region.
            const auto start=std::chrono::steady_clock::now();
            for (int i=0;i<repeat;++i) spmm(method,tile_row,a,b,c);
            const auto end=std::chrono::steady_clock::now();
            const double elapsed_us=std::chrono::duration<double,std::micro>(end-start).count()/repeat;
            std::printf("Average kernel (method %d) execution time %f (us)\n",method,elapsed_us);
            for (size_t i=0;i<c.size();++i)
                if (!std::isfinite(c[i]) || !std::isfinite(golden[i]) || std::fabs(c[i]-golden[i])>1e-2) {
                    std::printf("b_ncols 256 kernel method %d: results mismatch %f %f\n",method,c[i],golden[i]);
                    ok=false; break;
                }
            // Source goto NEXT_METHOD can retry forever after a mismatch;
            // serial reports it once and proceeds through all four methods.
            std::fflush(stdout);
        }
        std::printf("%s\n",ok?"PASS":"FAIL");
    } catch (const std::exception& e) { std::printf("%s\n",e.what()); return 1; }
    return 0; // Source reports numerical verification on stdout.
}
