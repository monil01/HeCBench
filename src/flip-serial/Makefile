CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
TARGET = main

all: $(TARGET)

$(TARGET): main.o kernel.o
	$(CXX) $(CXXFLAGS) main.o kernel.o -o $@

%.o: %.cpp kernel.h reference.h state_io.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	$(LAUNCHER) ./$(TARGET) 3 1024 100

clean:
	rm -f $(TARGET) *.o

accuracy: accuracy.cpp kernel.cpp kernel.h reference.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.cpp -o $@

check: accuracy
	./accuracy

.PHONY: all run clean check
