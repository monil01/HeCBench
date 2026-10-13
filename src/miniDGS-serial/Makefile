CXX ?= g++
N = 6
NP = 2
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Dp_N=$(N) -DNDG3d -Iinclude
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
sources = main.cpp Mesh3d.cpp Utils.cpp Connectivity.cpp StartUp3d.cpp InitCPU3d.cpp MaxwellsRHS3d.cpp Accuracy.cpp
objects = $(sources:.cpp=.o)
main: $(objects)
	$(CXX) $(CXXFLAGS) $(objects) -o $@ $(EXTRA_LDFLAGS)
%.o: %.cpp include/fem.h include/Mesh.h
	$(CXX) $(CXXFLAGS) -c $< -o $@
StartUp3d.o: include/data3dN06.h
clean:
	rm -f main $(objects) main-sanitize
run: main
	$(LAUNCHER) ./main Meshes/FS_K01022.neu
check: main
	./main Meshes/FS_K01022.neu --check
.PHONY: clean run check
