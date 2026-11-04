CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
TARGET := main

.PHONY: all run clean
all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET) 100000 10

clean:
	rm -f $(TARGET) *.o
