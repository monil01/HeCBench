CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic

program := main

.PHONY: all clean run
all: $(program)

$(program): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(program)
	./$(program) 3 128 784 512 10 0 0 100
	./$(program) 3 128 784 512 10 0 1 100
	./$(program) 3 128 784 512 10 1 0 100
	./$(program) 3 128 784 512 10 1 1 100

clean:
	rm -f $(program)

accuracy: accuracy.cpp main.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy
