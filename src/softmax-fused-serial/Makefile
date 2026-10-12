CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -pedantic

all: softmax-fused

softmax-fused: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

run: softmax-fused
	./softmax-fused 2 2 8 16 2

clean:
	rm -f softmax-fused
