// COO scatter with exact integer cents, independent of CSR tile computation.
#define main benchmark_main
#include "main.cpp"
#undef main
#include <set>

static std::vector<Edge> raw_edges(const char* path,int& rows,int& cols) {
    std::ifstream file(path);
    std::string line,magic,object,format,type,storage;
    std::getline(file,line);
    std::istringstream(line)>>magic>>object>>format>>type>>storage;
    do { std::getline(file,line); } while (file && (line.empty() || line[0]=='%'));
    int count=0;
    std::istringstream(line)>>rows>>cols>>count;
    std::vector<Edge> result;
    std::set<std::pair<int,int>> unique;
    for (int p=0;p<count;++p) {
        int i,j; file>>i>>j; --i; --j;
        if (type!="pattern") { long double ignored; file>>ignored; }
        if (storage=="symmetric") {
            if (i!=j) { unique.insert({i,j}); unique.insert({j,i}); }
        } else result.push_back({i,j});
    }
    if (storage=="symmetric") for (const auto& pair:unique) result.push_back({pair.first,pair.second});
    return result;
}

static bool test(const char* path,bool standard) {
    int nrows,ncols;
    const auto entries=raw_edges(path,nrows,ncols);
    const Matrix a=read_matrix(path);
    if (a.nrows!=nrows || a.ncols!=ncols || a.edges.size()!=entries.size()) return false;
    auto b=initialize_dense(a.ncols);
    // Check host libc RNG initialization against independently sampled goldens.
    const int first_cents[]={43,-37,23,-20,29,-19,45,-28,-24,-49};
    for (size_t i=0;i<10;++i) if (b[i]!=float(first_cents[i])/100) return false;
    // Dense output oracle: scatter raw COO entries by feature, accumulating
    // integer cents exactly. It doesn't use the CSR offsets/columns or spmm.
    std::vector<float> expected(size_t(nrows)*256);
    std::vector<int64_t> column(nrows);
    for (int k=0;k<256;++k) {
        std::fill(column.begin(),column.end(),0);
        for (const Edge& e:entries) column[e.row]+=std::lround(double(b[size_t(e.col)*256+k])*100);
        for (int i=0;i<nrows;++i) expected[size_t(i)*256+k]=float(double(column[i])/100);
    }
    std::vector<float> got(expected.size(),NAN);
    double max_error=0;
    for (int method=1;method<=4;++method) {
        for (int tile: (standard?std::vector<int>{8}:std::vector<int>{1,3,8,32})) {
            std::fill(got.begin(),got.end(),NAN);
            spmm(method,tile,a,b,got);
            for (size_t i=0;i<got.size();++i) {
                const double error=std::fabs(double(got[i])-expected[i]);
                max_error=std::max(max_error,error);
                if (!std::isfinite(got[i]) || error>1e-2) {
                    std::fprintf(stderr,"Oracle mismatch method=%d tile=%d index=%zu got=%g expected=%g\n",
                                 method,tile,i,got[i],expected[i]); return false;
                }
            }
        }
    }
    std::printf("PASS exact-cent raw COO oracle %s rows=%d columns=%d nnz=%zu max_abs_error=%g\n",
                path,nrows,ncols,entries.size(),max_error);
    return true;
}

int main(int argc,char** argv) {
    try {
        if (!test("smoke-general.mtx",false) || !test("smoke-symmetric.mtx",false) ||
            !test("smoke-long-row.mtx",false)) return 1;
        if (argc>1 && !test(argv[1],true)) return 1;
    } catch (const std::exception& e) { std::fprintf(stderr,"Accuracy error: %s\n",e.what()); return 1; }
}
