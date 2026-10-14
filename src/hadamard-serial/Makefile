CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
program = main

$(program): main.cpp half.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@

run: $(program)
	./$(program) 1024 100
	./$(program) 32768 100

accuracy: accuracy.cpp main.cpp half.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy

clean:
	rm -f $(program) accuracy
.PHONY: run check clean
