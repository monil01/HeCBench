CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET) 

clean:
	rm -f $(TARGET) *.o
