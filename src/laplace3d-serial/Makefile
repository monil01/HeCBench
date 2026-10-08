CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp kernel.h reference.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 32 16 16 4 1

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
