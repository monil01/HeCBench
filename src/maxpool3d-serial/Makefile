CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
override CXXFLAGS += -Wextra -fno-fast-math -ffp-contract=off -fno-lto
LAUNCHER ?=

program = main
obj = main.o kernel.o source_cpu.o capture.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp pool.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 2048 2048 96 100

accuracy: accuracy.cpp kernel.cpp source_cpu.cpp pool.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.cpp source_cpu.cpp -o $@
