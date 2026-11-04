CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall
TARGET := main

.PHONY: all run clean
all: $(TARGET)
$(TARGET): main.cpp kernels.h low_precision.h reference.h
	$(CXX) $(CXXFLAGS) $< -o $@
run: $(TARGET)
	./$(TARGET) 8 8 4 4 1
clean:
	rm -f $(TARGET) *.o
