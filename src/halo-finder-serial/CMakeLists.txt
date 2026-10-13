add_executable(halo-finder-serial ForceTreeTest.cxx ForceLaw.cxx BHForceTree.cxx
  RCBForceTree.cxx TreeMath.cxx Partition.cxx Timings.cxx Timer.cxx)
target_include_directories(halo-finder-serial PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(halo-finder-serial PRIVATE RCB_UNTHREADED_BUILD
  USE_SERIAL_COSMO ID_64 POSVEL_32 GRID_32 LONG_INTEGER)
target_compile_features(halo-finder-serial PRIVATE cxx_std_17)
target_link_libraries(halo-finder-serial PRIVATE m)
