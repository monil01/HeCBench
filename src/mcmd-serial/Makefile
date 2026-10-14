CXX = g++
CXXFLAGS = -O3 -std=c++17 -Wall
CPPFLAGS += -I../mcmd-cuda -DGPU
SOURCE_HELPERS := $(wildcard ../mcmd-cuda/*.cpp)

main: main.cpp force_kernel.cpp state_io.h $(SOURCE_HELPERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EXTRA_CFLAGS) main.cpp force_kernel.cpp -o $@ $(LDFLAGS)

# Original code writes outputs in its cwd: use owned copies of tracked inputs.
dataset/input.pqr: ../mcmd-cuda/dataset/input.pqr
	mkdir -p dataset
	cp $< $@
dataset/mcmd.inp: ../mcmd-cuda/dataset/mcmd.inp
	mkdir -p dataset
	cp $< $@
data: dataset/input.pqr dataset/mcmd.inp
run: main data
	cd dataset && $(LAUNCHER) ../main mcmd.inp
accuracy: accuracy.cpp main.cpp force_kernel.cpp source_cpu.cpp state_io.h $(SOURCE_HELPERS) ../mcmd-omp/force_kernel.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EXTRA_CFLAGS) -Wno-unknown-pragmas accuracy.cpp force_kernel.cpp source_cpu.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy
check_trace: check_trace.cpp
	$(CXX) $(CXXFLAGS) $(EXTRA_CFLAGS) $< -o $@ $(LDFLAGS)
clean:
	$(RM) main accuracy check_trace main.o force_kernel.o
.PHONY: data run check clean
