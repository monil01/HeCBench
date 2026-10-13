add_executable(word2vec-serial cbow.cpp word2vec.cpp)
target_compile_features(word2vec-serial PRIVATE cxx_std_17)
target_compile_options(word2vec-serial PRIVATE -ffp-contract=off)
