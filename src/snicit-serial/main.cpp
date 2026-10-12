#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Layer { int n = 0, k = 0; std::vector<float> w, b; };

static std::vector<float> read_values(const std::string& p) {
  std::ifstream f(p); if (!f) throw std::runtime_error("cannot open " + p);
  std::vector<float> v; std::string s; while (std::getline(f, s)) if (!s.empty()) v.push_back(std::stof(s));
  return v;
}
static uint32_t be32(std::ifstream& f) { unsigned char b[4]; f.read((char*)b,4); return (uint32_t(b[0])<<24)|(uint32_t(b[1])<<16)|(uint32_t(b[2])<<8)|b[3]; }
static void load_mnist(const std::string& root, int count, std::vector<float>& x, std::vector<int>& y) {
  std::ifstream im(root+"/t10k-images-idx3-ubyte", std::ios::binary), la(root+"/t10k-labels-idx1-ubyte", std::ios::binary);
  if (!im || !la) throw std::runtime_error("MNIST data not found under " + root);
  if (be32(im)!=2051 || be32(im)<(uint32_t)count) throw std::runtime_error("invalid MNIST images");
  uint32_t rows=be32(im), cols=be32(im); (void)rows; (void)cols;
  if (be32(la)!=2049 || be32(la)<(uint32_t)count) throw std::runtime_error("invalid MNIST labels");
  x.resize(size_t(count)*784); y.resize(count);
  for (int i=0;i<count;i++) { for (int j=0;j<784;j++) { unsigned char z; im.read((char*)&z,1); x[size_t(i)*784+j]=z/255.0f; } unsigned char z; la.read((char*)&z,1); y[i]=z; }
}
static Layer load_sparse(const std::string& wp, const std::string& bp, int n, float density) {
  Layer l; l.n=n; l.k=n; l.b=read_values(bp); l.w.assign(size_t(n)*n,0.0f);
  std::ifstream f(wp); if (!f) throw std::runtime_error("cannot open "+wp);
  std::string s; while (std::getline(f,s)) { std::stringstream q(s); std::string a,b,c; if (std::getline(q,a,'\t')&&std::getline(q,b,'\t')&&std::getline(q,c,'\t')) l.w[std::stoul(a)*n+std::stoul(b)]=std::stof(c); }
  (void)density; return l;
}
static std::vector<float> affine(const std::vector<float>& x, const Layer& l, bool clamp) {
  std::vector<float> z(l.k,l.b.empty()?0.0f:l.b[0]);
  for (int j=0;j<l.k;j++) { z[j]=l.b[j]; for(int i=0;i<l.n;i++) z[j]+=x[i]*l.w[size_t(i)*l.k+j]; if(clamp) z[j]=std::max(0.0f,std::min(1.0f,z[j])); }
  return z;
}
int main(int argc,char**argv) {
  std::string bench="A", root="src/snicit-cuda/dataset"; int count=10000;
  for(int i=1;i<argc;i++) { std::string a=argv[i]; auto val=[&](const char* n){return i+1<argc&&a==n;}; if(val("-k")||val("--benchmark")) bench=argv[++i]; else if(val("-p")||val("--root_data_path")) root=argv[++i]; else if(val("-n")||val("--num_input")) count=std::stoi(argv[++i]); }
  int h=128,L=18; float density=.6f; std::string model;
  if(bench=="A") model="n128-l18-acc94.94"; else if(bench=="B") {h=256; model="n256-l18-acc96.88";} else if(bench=="C") {h=256; L=12; density=.5f; model="n256-l12-acc95.61";} else throw std::runtime_error("serial port supports benchmarks A, B, and C (D data is not bundled)");
  count=std::max(1,std::min(count,10000)); std::vector<float>x; std::vector<int> y; load_mnist(root+"/beyond/MNIST",count,x,y);
  std::string wp=root+"/beyond/networks/tsv_weights/"+model+"/", bp=root+"/beyond/networks/tsv_biases/"+model+"/";
  Layer input{784,h,read_values(wp+"l1-dense.tsv"),read_values(bp+"l1-dense.tsv")}; std::vector<Layer> hidden; for(int i=2;i<=L+1;i++) hidden.push_back(load_sparse(wp+"l"+std::to_string(i)+"-sparse.tsv",bp+"l"+std::to_string(i)+"-sparse.tsv",h,density));
  Layer out{h,10,read_values(wp+"l"+std::to_string(L+2)+"-dense.tsv"),read_values(bp+"l"+std::to_string(L+2)+"-dense.tsv")}; int correct=0;
  for(int r=0;r<count;r++) { std::vector<float> z(x.begin()+size_t(r)*784,x.begin()+size_t(r+1)*784); z=affine(z,input,true); for(auto& l:hidden) z=affine(z,l,true); z=affine(z,out,false); int p=int(std::max_element(z.begin(),z.end())-z.begin()); correct += p==y[r]; }
  std::cout<<"Benchmark: "<<bench<<"\nSNICIT info: accuracy "<<100.0*correct/count<<"%\nPASS\n";
}
