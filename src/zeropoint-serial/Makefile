CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
override CXXFLAGS += -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto
TARGET := main

.PHONY: all run clean check

all: $(TARGET)

$(TARGET): main.o kernel.o reference.o capture.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -lm

%.o: %.cpp functions.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET) 10000000 100

check:
	python3 check.py

clean:
	rm -f $(TARGET) main.o kernel.o reference.o capture.o
