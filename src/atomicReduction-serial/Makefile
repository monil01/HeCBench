CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
TARGET = main

all: $(TARGET)

$(TARGET): main.o kernel.o
	$(CXX) $(CXXFLAGS) main.o kernel.o -o $@

%.o: %.cpp kernel.h source_cpu.h state_io.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET) main.o kernel.o accuracy

accuracy: accuracy.cpp kernel.cpp kernel.h source_cpu.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.cpp -o $@

check: accuracy
	./accuracy

.PHONY: all run clean check
