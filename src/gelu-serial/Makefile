CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

run: $(TARGET)
	./$(TARGET) 4 128 128 2

clean:
	rm -f $(TARGET) *.o
