#ifndef COORDINATES_FUNCTIONS_HPP
#define COORDINATES_FUNCTIONS_HPP
#include <cstddef>
#include "utils.hpp"
cartesian_2d<double> element_double(lonlat_2d<double>,lonlat_2d<double>);
cartesian_2d<float> element_float(lonlat_2d<float>,lonlat_2d<float>);
void transform(const lonlat_2d<double>*,cartesian_2d<double>*,int,lonlat_2d<double>);
void transform(const lonlat_2d<float>*,cartesian_2d<float>*,int,lonlat_2d<float>);
void reference(const lonlat_2d<double>*,cartesian_2d<double>*,int,lonlat_2d<double>);
void reference(const lonlat_2d<float>*,cartesian_2d<float>*,int,lonlat_2d<float>);
bool capture(unsigned,int,const void*,const void*,const void*,size_t);
#endif
