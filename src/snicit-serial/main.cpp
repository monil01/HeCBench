// Serial port of IDEA@CUHK SNICIT-beyond; original MIT license in LICENSE.
#include "snicit.hpp"
#include "CLI11/CLI11.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

#ifndef SNICIT_SOURCE_DIR
#define SNICIT_SOURCE_DIR "."
#endif

int main(int argc,char** argv) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559,"IEEE FP32 required");
    static_assert(sizeof(int)==4,"trace/source int layout required");
    const std::filesystem::path source(SNICIT_SOURCE_DIR);
    const auto local=source/"dataset";
    std::string root=std::filesystem::exists(local/"beyond/networks")?
        local.string():(source/"../snicit-cuda/dataset").lexically_normal().string();
    std::string benchmark="A",trace;
    int count=10000,batch=10000,threshold=-1;
    CLI::App app{"SNICIT-beyond"};
    app.add_option("-k,--benchmark",benchmark,"A, B, C, D");
    app.add_option("-p,--root_data_path",root,"root dataset directory");
    app.add_option("-n,--num_input",count,"default is 10000");
    app.add_option("-b,--batch_size",batch,"default is 10000");
    app.add_option("-t,--threshold",threshold,"default is l/2");
    app.add_option("--trace",trace,"diagnostic stage tensors (not enabled in standard runs)");
    CLI11_PARSE(app,argc,argv);
    try {
        if(count<=0 || count>10000) throw std::runtime_error("num_input must be in [1,10000]");
        if(batch<=0) throw std::runtime_error("batch_size must be positive");
        std::cout<<"Benchmark: "<<benchmark<<std::endl;
        std::cout<<"Constructing SNICIT method......\npreprocessing......\n";
        const auto prep_start=std::chrono::steady_clock::now();
        const snicit::Model model=snicit::load_model(root,benchmark,threshold);
        const snicit::Data data=snicit::load_data(root,model,count);
        std::cout<<"finished preprocessing in "<<
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-prep_start).count()
            <<"ms"<<std::endl;
        std::cout<<"inferring......\n";
        const auto start=std::chrono::steady_clock::now();
        snicit::Timing timing;
        int correct=0,round=0;
        for(int begin=0;begin<count;) {
            const int rows=std::min(batch,count-begin);
            std::cout<<"[round "<<round<<"] begins: "<<std::endl;
            const auto first=data.input.begin()+size_t(begin)*model.input_size;
            const std::vector<float> input(first,first+size_t(rows)*model.input_size);
            const auto logits=snicit::run_batch(model,input,rows,round,timing,trace);
            for(int r=0;r<rows;++r)
                correct+=snicit::prediction(logits.data()+size_t(r)*10)==data.labels[begin+r];
            begin+=rows; ++round;
        }
        std::cout<<"SNICIT info: accuracy "<<100*(float(correct)/float(count))<<"%"
            <<" runtime "<<timing.sparse_us/1000.0<<"ms"
            <<" avgpost "<<timing.post_us/(1000*(model.layers-model.threshold))<<"ms"<<std::endl;
        std::cout<<"[Total] finished inferring in "<<
            std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start).count()/1000.0
            <<"ms"<<std::endl;
    } catch(const std::exception& error) {
        std::cerr<<"ERROR: "<<error.what()<<std::endl;
        return 1;
    }
    return 0;
}
