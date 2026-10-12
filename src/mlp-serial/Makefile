CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic

program := main

.PHONY: all clean run
all: $(program)

$(program): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(program)
	./$(program) 3 16 32 24 7 0 0 3
	./$(program) 3 16 32 24 7 0 1 3
	./$(program) 3 16 32 24 7 1 0 3
	./$(program) 3 16 32 24 7 1 1 3

clean:
	rm -f $(program)
