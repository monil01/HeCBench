CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	./main
smoke: main
	./main --smoke
check: main
	./main --check
clean:
	rm -f main
.PHONY: run smoke check clean
