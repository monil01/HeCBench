CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp reference.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@

run: $(TARGET)
	./$(TARGET) 3 16 2

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
