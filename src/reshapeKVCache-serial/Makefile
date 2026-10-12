CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: main

main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: main
	./main 1024 32 128 10 16

clean:
	rm -f main
