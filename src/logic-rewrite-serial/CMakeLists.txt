add_executable(logic-rewrite-serial aig_manager.cpp balance.cpp print.cpp refactor_core.cpp refactor.cpp refactor_mffc.cpp rewrite.cpp strash.cpp truth.cpp command_manager.cpp main.cpp)
target_compile_features(logic-rewrite-serial PRIVATE cxx_std_17)
