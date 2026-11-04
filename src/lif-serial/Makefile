CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra
CXXFLAGS += -fno-lto -fno-tree-vectorize -fno-tree-slp-vectorize
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp kernels.cpp kernels.h state_io.h reference.h Makefile
	$(CXX) $(CXXFLAGS) -c main.cpp -o main.o
	$(CXX) $(CXXFLAGS) -c kernels.cpp -o kernels.o
	$(CXX) $(CXXFLAGS) main.o kernels.o -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 10000 32 30000

clean:
	rm -f $(TARGET) main.o kernels.o

.PHONY: all run clean check
check:
	python3 check/gates.py
