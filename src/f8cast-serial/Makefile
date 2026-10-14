CXX ?= g++
CFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize

program = main

$(program): main.cpp
	$(CXX) $(CFLAGS) $< -o $@

clean:
	rm -f $(program) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 268435456 100

accuracy: accuracy.cpp main.cpp
	$(CXX) $(CFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy
