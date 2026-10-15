CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
LAUNCHER ?=

program = main
obj = main.o kernel.o source_cpu.o

.PHONY: all clean run

all: $(program)

accuracy: accuracy.o kernel.o source_cpu.o
	$(CXX) $(CXXFLAGS) $^ -o $@

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp filter.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100000000 256 100
