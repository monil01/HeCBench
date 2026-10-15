CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp kernel.cpp kernel.h reference.cpp state_io.cpp state_io.h
	$(CXX) $(CXXFLAGS) -c main.cpp -o main.o
	$(CXX) $(CXXFLAGS) -c kernel.cpp -o kernel.o
	$(CXX) $(CXXFLAGS) -c reference.cpp -o reference.o
	$(CXX) $(CXXFLAGS) -c state_io.cpp -o state_io.o
	$(CXX) $(CXXFLAGS) main.o kernel.o reference.o state_io.o -o $@ $(LDFLAGS)

run: $(TARGET)
	$(LAUNCHER) ./$(TARGET) 32 100

accuracy: accuracy.cpp kernel.cpp kernel.h reference.cpp state_io.cpp state_io.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.cpp reference.cpp state_io.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy --fixtures

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
