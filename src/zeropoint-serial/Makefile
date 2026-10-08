CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ -lm

run: $(TARGET)
	./$(TARGET) 100000 2

clean:
	rm -f $(TARGET) *.o
