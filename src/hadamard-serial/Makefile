CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic

PROGRAM := hadamard

.PHONY: all clean run

all: $(PROGRAM)

$(PROGRAM): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(PROGRAM)
	./$(PROGRAM) 1024 100

clean:
	rm -f $(PROGRAM)
