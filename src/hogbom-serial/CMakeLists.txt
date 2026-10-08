add_executable(hogbom-serial
  ../hogbom-cuda/main.cpp
  kernels.cpp
  ../hogbom-cuda/reference.cpp
  ../hogbom-cuda/timer.cpp)
target_include_directories(hogbom-serial PRIVATE ../hogbom-cuda)
target_compile_definitions(hogbom-serial PRIVATE VERIFY)
