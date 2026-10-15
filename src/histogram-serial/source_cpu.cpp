// TEST ONLY. Compile the actual original CPU reference and generator read-only.
// Preinclude standard headers outside the namespace, then retain source types,
// helpers and templates inside it. Uncalled original offload wrappers/driver
// are discarded by function-section GC; no OpenMP runtime is linked or invoked.
#include <sys/resource.h>
#include <stdio.h>
#include <math.h>
#include <float.h>
#include <string.h>
#include <string>
#include <vector>
#include <sstream>
#include <iostream>
#include <limits>
#include <chrono>
#include <map>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <omp.h>
namespace source_reference {
#include "../histogram-omp/histogram_compare_base.cpp"
}
void original_gold(int kind,const void* pixels,int width,int height,unsigned int* hist) {
    using namespace source_reference;
    if(kind==1)HistogramGold<1,256>((uchar1*)pixels,width,height,hist);
    else if(kind==2)HistogramGold<3,256>((uchar4*)pixels,width,height,hist);
    else HistogramGold<3,256>((float4*)pixels,width,height,hist);
}
void original_image(unsigned char* bytes,int width,int height,int entropy) {
    char name[]="source-reference";char* argv[]={name};
    source_reference::CommandLineArgs args(1,argv);
    source_reference::uchar4* pixels=nullptr;
    source_reference::GenerateRandomImage(pixels,width,height,entropy);
    memcpy(bytes,pixels,size_t(width)*height*4);free(pixels);
}
