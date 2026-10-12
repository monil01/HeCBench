CXX ?= g++
CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++17 -Wall -Wextra -O3

all: main

main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f main

run: main
	./main -f input/sssp_input.dat -c input/sssp_output.dat
