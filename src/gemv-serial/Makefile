CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
program := main

$(program): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) --size 512 --iter 10 --block_x 32 --block_y 4
