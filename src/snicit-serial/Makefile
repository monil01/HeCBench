CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

all: snicit
snicit: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: snicit
	./snicit $(ARGS)
clean:
	rm -f snicit
.PHONY: all run clean
