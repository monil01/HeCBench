add_executable(reverse-serial main.cpp kernel.cpp)
target_compile_options(reverse-serial PRIVATE -fno-lto)
