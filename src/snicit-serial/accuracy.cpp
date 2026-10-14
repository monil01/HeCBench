// Independent closed-form fixtures; production is not its own oracle.
#include "snicit.hpp"
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <vector>

static void require(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
int main() {
    try {
        const int n=128, rows=256;
        snicit::Layer input; input.n=784; input.k=n;
        input.weight.assign(size_t(784)*n,0); input.bias.assign(n,0.25f);
        input.weight[0]=0.5f;
        input.weight[size_t(4)*n+1]=-1.0f;
        input.weight[size_t(7)*n+2]=4.0f;
        std::vector<float> pixels(784); pixels[0]=pixels[4]=pixels[7]=0.5f;
        std::vector<float> dense;
        snicit::dense(pixels,input,1,true,dense);
        require(dense[0]==0.5f && dense[1]==0 && dense[2]==1 && dense[3]==0.25f,"dense affine/clipping");
        snicit::dense(pixels,input,1,false,dense);
        require(dense[0]==0.5f && dense[1]==-0.25f && dense[2]==2.25f,"unclipped dense output");

        snicit::Layer identity; identity.n=identity.k=n;
        identity.offsets.resize(n+1); std::iota(identity.offsets.begin(),identity.offsets.end(),0);
        identity.columns.resize(n); std::iota(identity.columns.begin(),identity.columns.end(),0);
        identity.values.assign(n,0.5f); identity.bias.assign(n,0.2f);
        std::vector<float> x(size_t(rows)*n,0);
        for(int j=0;j<8;++j) {
            x[size_t(1)*n+j]=-0.06f; // negative-only row must be excluded by the source coarse filter
            x[size_t(3)*n+j]=0.06f;
            x[size_t(5)*n+j]=0.04f;
            x[size_t(7)*n+j]=std::nextafter(0.04f,1.0f);
            x[size_t(11)*n+j]=0.051f;
        }
        const auto centers=snicit::seeds(x,rows,n);
        require(centers==std::vector<int>{0},"128 evenly spaced seeds and duplicate pruning");
        std::vector<int> lut;
        auto delta=x;
        auto active=snicit::cluster(delta,rows,n,centers,lut);
        require(active==std::vector<int>({0,3,7,11}),"positive-only coarse filter / 0.04 boundary");
        require(lut[0]==-1 && lut[1]==0 && lut[255]==0,"centroid lookup layout");
        require(delta[n]==-0.06f && delta[5*n]==0,"signed residual retention / strict threshold");
        std::vector<float> product;
        snicit::sparse(delta,identity,active,false,false,product);
        require(product[3*n]==0.03f && product[n]==0,"CSR active-row/no-bias multiplication");
        active=snicit::update(delta,product,identity,active,lut);
        require(active==std::vector<int>{0} && delta[3*n]==0 && delta[0]==0.2f,"post clipping/difference/filtering");
        snicit::sparse(delta,identity,active,false,false,product);
        active=snicit::update(delta,product,identity,active,lut);
        require(active==std::vector<int>{0} && delta[0]==0.3f,"centroid augmentation over repeated layers");
        snicit::recover(delta,n,lut);
        for(int r=0;r<rows;++r) for(int j=0;j<n;++j)
            require(delta[size_t(r)*n+j]==(r==1 && j<8?0.3f-0.06f:0.3f),"closed-form recovery of every row");

        std::vector<float> boundary_product(size_t(3)*n), boundary_delta(boundary_product.size());
        snicit::Layer boundary=identity; boundary.bias.assign(n,0);
        boundary_product[n]=0.05f;
        boundary_product[2*n]=std::nextafter(0.05f,0.0f);
        const auto boundary_active=snicit::update(boundary_delta,boundary_product,boundary,{0,1,2},{-1,0,0});
        require(boundary_active==std::vector<int>({0,1}) && boundary_delta[n]==0.05f && boundary_delta[2*n]==0,
                "source double-literal 0.05 strict comparison");
        const float ties[10]={1,1,0,0,0,0,0,0,0,0};
        require(snicit::prediction(ties)==0,"first maximum argmax tie");
        const float low[10]={-10001,-10000,-11000,-12000,-13000,-14000,-15000,-16000,-17000,-18000};
        require(snicit::prediction(low)==0,"source -10000 argmax initialization");
        std::cout<<"PASS independent closed-form dense/CSR/clustering/augmentation/filtering/recovery/argmax\n";
        std::cout<<"PASS strict 0.03/0.04/0.05 boundary and signed-residual source semantics\n";
    } catch(const std::exception& error) {
        std::cerr<<"FAIL: "<<error.what()<<'\n'; return 1;
    }
    return 0;
}
