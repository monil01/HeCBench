CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra

main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f main

run: main
	./main
