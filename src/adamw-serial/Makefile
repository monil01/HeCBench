CXX = g++
program = main
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -O3 -ffp-contract=off
LDFLAGS =
LAUNCHER ?=

$(program): main.cpp kernels.h oracle.h
	$(CXX) $(CXXFLAGS) main.cpp -o $(program) $(LDFLAGS)

clean:
	rm -f $(program) accuracy

run: $(program)
	$(LAUNCHER) ./$(program) 1000000 100

run-full: $(program)
	$(LAUNCHER) ./$(program) --variant full 1000000 100 5
	$(LAUNCHER) ./$(program) --variant full-julia 1000000 100 5
	$(LAUNCHER) ./$(program) --variant full-step 1000000 100

accuracy: accuracy.cpp kernels.h
	$(CXX) $(CXXFLAGS) accuracy.cpp -o accuracy $(LDFLAGS)

smoke: accuracy
	python3 check.py ./accuracy

.PHONY: clean run run-full smoke
