// Opaque per-element source functor. No trig, input or result caching.
#include "functions.hpp"
cartesian_2d<double> element_double(lonlat_2d<double> origin,lonlat_2d<double> loc){
 return to_cartesian_functor<double>(origin)(loc);
}
cartesian_2d<float> element_float(lonlat_2d<float> origin,lonlat_2d<float> loc){
 return to_cartesian_functor<float>(origin)(loc);
}
