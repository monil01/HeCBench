CC = g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
override CXXFLAGS += -fno-lto -ffp-contract=off
program = main

$(program): main.cpp kernels.cpp kernels.h
	$(CC) $(CXXFLAGS) main.cpp kernels.cpp -o $@

accuracy: accuracy.cpp kernels.cpp kernels.h
	$(CC) $(CXXFLAGS) accuracy.cpp kernels.cpp -o $@

check: accuracy
	./accuracy

clean:
	rm -f $(program) accuracy

run: $(program)
	./$(program) 8192 8192 1000
