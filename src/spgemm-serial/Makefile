CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off
main: main.cpp utils.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@
run: main
	./main 1024 1024 1024 1024 1000 1
	./main 4096 4096 4096 4096 1000 0
smoke: main
	./main 7 11 5 9 3 1
check: main
	./main --check
clean:
	rm -f main
.PHONY: run smoke check clean
