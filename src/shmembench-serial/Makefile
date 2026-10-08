CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET) 1 65536

clean:
	rm -f $(TARGET) *.o
