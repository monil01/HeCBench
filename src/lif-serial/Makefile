CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp reference.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 256 8 32

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
