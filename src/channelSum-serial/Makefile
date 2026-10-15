CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CXXFLAGS += -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto
TARGET := main

.PHONY: all run clean check

all: $(TARGET)

$(TARGET): main.o kernels.o reference.o
	$(CXX) $(CXXFLAGS) $^ -fno-lto -o $@

%.o: %.cpp kernels.h capture.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) 224 224 100

clean:
	rm -f $(TARGET) main.o kernels.o reference.o

check:
	python3 check/gates.py
