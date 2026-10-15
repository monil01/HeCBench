// Original source host reference API/body, opaque across all 10 host calls.
#include <algorithm>
#include "functions.hpp"
void reference(const lonlat_2d<double>*in,cartesian_2d<double>*out,int n,lonlat_2d<double> origin){
 std::transform(in,in+n,out,to_cartesian_functor<double>(origin));
}
void reference(const lonlat_2d<float>*in,cartesian_2d<float>*out,int n,lonlat_2d<float> origin){
 std::transform(in,in+n,out,to_cartesian_functor<float>(origin));
}
