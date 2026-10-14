CXX ?= g++
program = main
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off
CXXFLAGS += $(EXTRA_CFLAGS)

$(program): main.cpp reference.h parameters.h
	$(CXX) $(CXXFLAGS) main.cpp -o $(program)

clean:
	rm -f $(program)

run: $(program)
	$(LAUNCHER) ./$(program) 7 15 8000 100

accuracy: accuracy.cpp main.cpp reference.h parameters.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@

check: accuracy
	./accuracy
