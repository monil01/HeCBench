CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp common.h reference.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 2 4 64 2

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
