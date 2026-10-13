CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
LAUNCHER ?=
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	$(LAUNCHER) ./main 100
check: main
	./main --check
clean:
	rm -f main
.PHONY: run check clean
