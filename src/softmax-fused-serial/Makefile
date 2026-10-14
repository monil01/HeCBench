CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
CXXFLAGS += -ffp-contract=off
LAUNCHER ?=

all: softmax-fused

softmax-fused: main.cpp softmax.h dtype.h
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

run: softmax-fused
	$(LAUNCHER) ./softmax-fused 4 12 256 256 1000
	$(LAUNCHER) ./softmax-fused 4 12 1024 1024 1000
	$(LAUNCHER) ./softmax-fused 16 12 1024 1024 1000

clean:
	rm -f softmax-fused accuracy

accuracy: accuracy.cpp softmax.h dtype.h main.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@ -lm

check: accuracy
	./accuracy

.PHONY: all run clean check
