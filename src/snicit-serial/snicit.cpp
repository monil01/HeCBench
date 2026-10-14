// Scalar translation of original CUDA general.hpp/kernel.hpp/SNICIT.hpp.
// Copyright (c) 2023 IDEA@CUHK; original license retained in LICENSE.
#include "snicit.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace snicit {
namespace {
using Clock=std::chrono::steady_clock;
double microseconds(Clock::time_point start) {
    return double(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count());
}
std::vector<float> values(const std::string& path, size_t expected) {
    std::ifstream file(path);
    if(!file) throw std::runtime_error("cannot open "+path);
    std::vector<float> result;
    std::string line;
    while(std::getline(file,line)) {
        if(line.empty()) throw std::runtime_error("empty value in "+path);
        const float value=std::stof(line);
        if(!std::isfinite(value)) throw std::runtime_error("nonfinite value in "+path);
        result.push_back(value);
    }
    if(expected && result.size()!=expected)
        throw std::runtime_error("wrong value count in "+path);
    return result;
}
Layer dense_file(const std::string& weights, const std::string& biases, int n, int k) {
    Layer layer; layer.n=n; layer.k=k;
    layer.weight=values(weights,size_t(n)*k); layer.bias=values(biases,k);
    return layer;
}
Layer sparse_file(const std::string& weights, const std::string& biases, int n, int nnz) {
    Layer layer; layer.n=n; layer.k=n; layer.bias=values(biases,n);
    layer.offsets.assign(n+1,0);
    std::ifstream file(weights);
    if(!file) throw std::runtime_error("cannot open "+weights);
    std::string line; int previous=-1;
    while(std::getline(file,line)) {
        std::istringstream stream(line); int row, column; float value;
        if(!(stream>>row>>column>>value) || row<0 || row>=n || column<0 || column>=n ||
           row<previous || !std::isfinite(value))
            throw std::runtime_error("invalid/grouping error in CSR table "+weights);
        previous=row; ++layer.offsets[row+1];
        layer.columns.push_back(column); layer.values.push_back(value);
    }
    if(layer.values.size()!=size_t(nnz)) throw std::runtime_error("wrong CSR nonzero count in "+weights);
    for(int i=0;i<n;++i) layer.offsets[i+1]+=layer.offsets[i];
    return layer;
}
uint32_t be32(std::ifstream& file) {
    unsigned char b[4];
    if(!file.read(reinterpret_cast<char*>(b),4)) throw std::runtime_error("truncated IDX header");
    return uint32_t(b[0])<<24|uint32_t(b[1])<<16|uint32_t(b[2])<<8|b[3];
}
void trace_floats(const std::string& root, int round, const std::string& tag,
                  const std::vector<float>& data) {
    if(root.empty()) return;
    std::filesystem::create_directories(root);
    std::ofstream out(root+"/round"+std::to_string(round)+"_"+tag+".f32",std::ios::binary);
    if(!out || (!data.empty() && !out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(float))))
        throw std::runtime_error("cannot write trace "+root);
}
void trace_ints(const std::string& root, int round, const std::string& tag,
                const std::vector<int>& data) {
    if(root.empty()) return;
    std::filesystem::create_directories(root);
    std::ofstream out(root+"/round"+std::to_string(round)+"_"+tag+".i32",std::ios::binary);
    if(!out || (!data.empty() && !out.write(reinterpret_cast<const char*>(data.data()),data.size()*sizeof(int))))
        throw std::runtime_error("cannot write trace "+root);
}
}

Model load_model(const std::string& root, const std::string& benchmark, int threshold) {
    Model model; std::string name; float density=0.6f;
    if(benchmark=="A") { name="n128-l18-acc94.94"; model.neurons=128; model.layers=18; }
    else if(benchmark=="B") { name="n256-l18-acc96.88"; model.neurons=256; model.layers=18; }
    else if(benchmark=="C") { name="n256-l12-acc95.61"; model.neurons=256; model.layers=12; density=0.5f; }
    else if(benchmark=="D") { name="n256-l12-acc75.86"; model.neurons=256; model.layers=12; density=0.5f; model.cifar=true; }
    else throw std::runtime_error("Error benchmark. Please correct your benchmark name");
    model.threshold=threshold==-1?(model.layers==18?8:6):threshold;
    if(model.threshold<0 || model.threshold>=model.layers) throw std::runtime_error("threshold must be in [0, layers)");
    model.input_size=model.cifar?model.neurons:784;
    const std::string wp=root+"/beyond/networks/tsv_weights/"+name+"/";
    const std::string bp=root+"/beyond/networks/tsv_biases/"+name+"/";
    const int offset=model.cifar?1:2;
    if(!model.cifar) model.input=dense_file(wp+"l1-dense.tsv",bp+"l1-dense.tsv",784,model.neurons);
    const int nnz=int(std::round(float(model.neurons*model.neurons)*density));
    for(int l=0;l<model.layers;++l) {
        const std::string file="l"+std::to_string(l+offset)+"-sparse.tsv";
        model.hidden.push_back(sparse_file(wp+file,bp+file,model.neurons,nnz));
    }
    const std::string file="l"+std::to_string(model.layers+offset)+"-dense.tsv";
    model.output=dense_file(wp+file,bp+file,model.neurons,10);
    return model;
}

Data load_data(const std::string& root, const Model& model, int count) {
    Data data; data.labels.resize(count); data.input.resize(size_t(count)*model.input_size);
    const std::string path=root+"/beyond/"+(model.cifar?"CIFAR-10/":"MNIST/");
    if(model.cifar) {
        const std::vector<float> input=values(path+"cifar-input.txt",0);
        if(input.size()%256 || input.size()<data.input.size()) throw std::runtime_error("truncated CIFAR features");
        std::copy_n(input.begin(),data.input.size(),data.input.begin());
        std::ifstream labels(path+"cifar-label.bin",std::ios::binary);
        if(!labels) throw std::runtime_error("cannot open "+path+"cifar-label.bin");
        for(int i=0;i<count;++i) {
            unsigned char label;
            labels.seekg(std::streamoff(i)*3073);
            if(!labels.read(reinterpret_cast<char*>(&label),1)) throw std::runtime_error("truncated CIFAR labels");
            data.labels[i]=label;
        }
    } else {
        std::ifstream images(path+"t10k-images-idx3-ubyte",std::ios::binary);
        std::ifstream labels(path+"t10k-labels-idx1-ubyte",std::ios::binary);
        if(!images || !labels) throw std::runtime_error("MNIST data not found under "+path);
        if(be32(images)!=2051 || be32(images)<uint32_t(count)) throw std::runtime_error("invalid MNIST images");
        const uint32_t height=be32(images), width=be32(images);
        if(height!=28 || width!=28) throw std::runtime_error("invalid MNIST dimensions");
        if(be32(labels)!=2049 || be32(labels)<uint32_t(count)) throw std::runtime_error("invalid MNIST labels");
        for(int i=0;i<count;++i) {
            unsigned char pixels[784], label;
            if(!images.read(reinterpret_cast<char*>(pixels),784) || !labels.read(reinterpret_cast<char*>(&label),1))
                throw std::runtime_error("truncated MNIST data");
            for(int j=0;j<784;++j) data.input[size_t(i)*784+j]=float(double(pixels[j])/255.0);
            data.labels[i]=label;
        }
    }
    for(int label:data.labels) if(label<0 || label>=10) throw std::runtime_error("label outside [0,10)");
    return data;
}

float clip(float value) { return std::min(1.0f,std::max(0.0f,value)); }

void dense(const std::vector<float>& input, const Layer& layer, int rows,
           bool clipping, std::vector<float>& output) {
    output.resize(size_t(rows)*layer.k);
    const int lanes_y=1024/layer.k;
    for(int r=0;r<rows;++r) {
        float* dest=output.data()+size_t(r)*layer.k;
        std::copy(layer.bias.begin(),layer.bias.end(),dest);
        // Canonical logical CUDA thread order; contributions for each column
        // visit y=0,1,... and then i=y,y+blockDim.y,... (atomics are unordered on GPU).
        for(int y=0;y<lanes_y;++y) for(int i=y;i<layer.n;i+=lanes_y) {
            const float value=input[size_t(r)*layer.n+i];
            if(value==0) continue;
            for(int j=0;j<layer.k;++j) dest[j]+=value*layer.weight[size_t(i)*layer.k+j];
        }
        if(clipping) for(int j=0;j<layer.k;++j) dest[j]=clip(dest[j]);
    }
}

void sparse(const std::vector<float>& input, const Layer& layer,
            const std::vector<int>& rows, bool with_bias, bool clipping,
            std::vector<float>& output) {
    output.assign(input.size(),0.0f);
    const int lanes_x=1024/layer.n;
    for(int r:rows) {
        float* dest=output.data()+size_t(r)*layer.k;
        if(with_bias) std::copy(layer.bias.begin(),layer.bias.end(),dest);
        for(int i=0;i<layer.n;++i) {
            const float value=input[size_t(r)*layer.n+i];
            if(value==0) continue;
            for(int x=0;x<lanes_x;++x)
                for(int p=layer.offsets[i]+x;p<layer.offsets[i+1];p+=lanes_x)
                    dest[layer.columns[p]]+=value*layer.values[p];
        }
        if(clipping) for(int j=0;j<layer.k;++j) dest[j]=clip(dest[j]);
    }
}

std::vector<int> seeds(const std::vector<float>& input, int rows, int neurons) {
    const int seed_size=128;
    std::vector<int> candidates(seed_size);
    for(int s=0;s<seed_size;++s) candidates[s]=s*rows/seed_size;
    for(int i=0;i<seed_size;++i) if(candidates[i]!=-1) {
        const int center=candidates[i];
        for(int s=0;s<seed_size;++s) if(s!=i && candidates[s]!=-1) {
            int count=0;
            for(int j=0;j<neurons;++j)
                count+=std::abs(input[size_t(candidates[s])*neurons+j]-input[size_t(center)*neurons+j])>0.03f;
            if(float(count)<float(neurons)*0.03f) candidates[s]=-1;
        }
    }
    std::vector<int> result;
    for(int candidate:candidates) if(candidate!=-1) result.push_back(candidate);
    return result;
}

std::vector<int> cluster(std::vector<float>& input, int rows, int neurons,
                         const std::vector<int>& centers, std::vector<int>& lut) {
    lut.assign(rows,0); // Defined noncentroid state; source allocation leaves it uninitialized.
    for(int center:centers) lut[center]=-1;
    std::vector<int> active;
    for(int r=0;r<rows;++r) {
        if(lut[r]==-1) { active.push_back(r); continue; }
        int closest=-1, minimum=neurons+1;
        for(int center:centers) {
            int distance=0;
            for(int j=0;j<neurons;++j)
                distance+=std::abs(input[size_t(center)*neurons+j]-input[size_t(r)*neurons+j])>0.04f;
            if(distance<minimum) { minimum=distance; closest=center; }
        }
        lut[r]=closest;
        bool positive=false;
        for(int j=0;j<neurons;++j) {
            float& value=input[size_t(r)*neurons+j];
            const float difference=value-input[size_t(closest)*neurons+j];
            value=std::abs(difference)>0.04f?difference:0.0f;
            positive=positive || value>0;
        }
        // Original coarse kernel counts positive values, not all nonzero values.
        if(positive) active.push_back(r);
    }
    return active;
}

std::vector<int> update(std::vector<float>& delta, const std::vector<float>& product,
                        const Layer& layer, const std::vector<int>& active,
                        const std::vector<int>& lut) {
    std::vector<int> next;
    for(int r:active) {
        bool nonempty=false;
        for(int j=0;j<layer.k;++j) {
            float value;
            if(lut[r]==-1) value=clip(product[size_t(r)*layer.k+j]+layer.bias[j]);
            else {
                const float center=product[size_t(lut[r])*layer.k+j];
                const float difference=clip(center+layer.bias[j]+product[size_t(r)*layer.k+j])-clip(center+layer.bias[j]);
                // Source uses the double literal 0.05 for this comparison.
                value=std::abs(difference)>0.05?difference:0.0f;
            }
            delta[size_t(r)*layer.k+j]=value;
            nonempty=nonempty || value!=0;
        }
        if(lut[r]==-1 || nonempty) next.push_back(r);
    }
    return next;
}

void recover(std::vector<float>& delta, int neurons, const std::vector<int>& lut) {
    for(size_t r=0;r<lut.size();++r) if(lut[r]!=-1)
        for(int j=0;j<neurons;++j) delta[r*neurons+j]+=delta[size_t(lut[r])*neurons+j];
}

int prediction(const float* logits, int classes) {
    int result=0; float maximum=-10000.0f;
    for(int j=0;j<classes;++j) if(logits[j]>maximum) { maximum=logits[j]; result=j; }
    return result;
}

std::vector<float> run_batch(const Model& model, const std::vector<float>& input,
                            int rows, int round, Timing& timing,
                            const std::string& trace_directory) {
    std::vector<float> current, next;
    if(model.cifar) current=input;
    else dense(input,model.input,rows,true,current);
    trace_floats(trace_directory,round,"input",current);
    std::vector<int> all(rows); std::iota(all.begin(),all.end(),0);
    const auto sparse_start=Clock::now(), pre_start=Clock::now();
    for(int l=0;l<model.threshold;++l) {
        sparse(current,model.hidden[l],all,true,true,next);
        current.swap(next); std::fill(next.begin(),next.end(),0.0f);
        trace_floats(trace_directory,round,"pre"+std::to_string(l),current);
    }
    std::cout<<"[**pre conv**] "<<microseconds(pre_start)/1000.0<<"ms\n";
    const auto cluster_start=Clock::now();
    const std::vector<int> centers=seeds(current,rows,model.neurons);
    std::vector<int> lut, active=cluster(current,rows,model.neurons,centers,lut);
    std::cout<<"[**cluster-based conversion**] finished in "<<microseconds(cluster_start)/1000.0<<"ms\n";
    trace_ints(trace_directory,round,"seeds",centers);
    trace_ints(trace_directory,round,"lut",lut);
    trace_ints(trace_directory,round,"active",active);
    trace_floats(trace_directory,round,"cluster",current);
    const auto post_start=Clock::now();
    for(int l=model.threshold;l<model.layers;++l) {
        const auto layer_start=Clock::now();
        sparse(current,model.hidden[l],active,false,false,next);
        active=update(current,next,model.hidden[l],active,lut);
        std::fill(next.begin(),next.end(),0.0f);
        std::cout<<"[**post convergence**]finished layer "<<l<<" in "<<microseconds(layer_start)/1000.0<<"ms\n";
        trace_floats(trace_directory,round,"post"+std::to_string(l),current);
        trace_ints(trace_directory,round,"active"+std::to_string(l),active);
    }
    timing.post_us=microseconds(post_start);
    std::cout<<"[**post convergence**]finished in "<<timing.post_us/1000.0<<"ms\n";
    const auto recovery_start=Clock::now();
    recover(current,model.neurons,lut);
    std::cout<<"[**recovery**]finished in "<<microseconds(recovery_start)/1000.0<<"ms\n";
    timing.sparse_us+=microseconds(sparse_start);
    trace_floats(trace_directory,round,"recovery",current);
    std::vector<float> logits;
    dense(current,model.output,rows,false,logits);
    trace_floats(trace_directory,round,"logits",logits);
    return logits;
}
}
