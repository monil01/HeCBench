CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra

program = main

$(program): main.cpp Makefile
	$(CXX) $(CXXFLAGS) main.cpp -o $@

all: $(program)

run: $(program)
	./$(program) 32 32 32 96 96 3 1

clean:
	rm -f $(program)
