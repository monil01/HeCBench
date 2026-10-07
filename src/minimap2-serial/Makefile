CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -I./include
LAUNCHER ?=

program = main
obj = src/main.o src/host_data_io.o src/host_kernel.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp include/datatypes.h include/host_data_io.h include/host_kernel.h include/kernel_common.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) test-input.txt kernel-out.txt
	cmp kernel-out.txt expected-output.txt
