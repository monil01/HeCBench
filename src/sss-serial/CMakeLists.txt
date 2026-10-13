find_package(GSL REQUIRED)
add_executable(sss-serial main.cpp)
target_link_libraries(sss-serial PRIVATE GSL::gsl GSL::gslcblas)
target_compile_features(sss-serial PRIVATE cxx_std_17)
