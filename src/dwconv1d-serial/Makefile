CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CXXFLAGS += -ffp-contract=off

main: main.cpp oracle.h source_fp32.h
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f main accuracy

run: main
	./main

accuracy: accuracy.cpp main.cpp oracle.h source_fp32.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy

.PHONY: clean run check
