CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
override CXXFLAGS += -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto
TARGET := main

.PHONY: all run clean check

all: $(TARGET)

$(TARGET): main.o block.o kernel.o alloc.o reference.o
	$(CXX) $(CXXFLAGS) $^ -o $@

%.o: %.cpp block.hpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) 2227104 100

check:
	python3 check.py

clean:
	rm -f $(TARGET) main.o block.o kernel.o alloc.o reference.o
