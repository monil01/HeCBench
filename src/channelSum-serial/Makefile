CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET) 16 16 1

clean:
	rm -f $(TARGET) *.o
