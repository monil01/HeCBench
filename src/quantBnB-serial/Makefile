CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
LAUNCHER ?=

program = main
obj = main.o kernel.o source_cpu.o capture.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp quant.h code.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) check $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 16777216 100

check: check.cpp kernel.o source_cpu.o quant.h
	$(CXX) $(CXXFLAGS) check.cpp kernel.o source_cpu.o -o $@
