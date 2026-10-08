add_executable(srad-serial
    main.cpp
    util/graphics/graphics.c
    util/graphics/resize.c)

set_source_files_properties(
    util/graphics/graphics.c
    util/graphics/resize.c
    PROPERTIES LANGUAGE CXX)

target_link_libraries(srad-serial m)
