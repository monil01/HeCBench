CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	./main 90112 165
smoke: main
	./main 97 31
check: main
	./main --check
clean:
	rm -f main corrs.txt
.PHONY: run smoke check clean
