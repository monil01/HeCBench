add_executable(miniDGS-serial main.cpp Mesh3d.cpp Utils.cpp Connectivity.cpp StartUp3d.cpp InitCPU3d.cpp MaxwellsRHS3d.cpp Accuracy.cpp)
target_compile_features(miniDGS-serial PRIVATE cxx_std_17)
target_compile_definitions(miniDGS-serial PRIVATE NDG3d p_N=6)
target_include_directories(miniDGS-serial PRIVATE include)
