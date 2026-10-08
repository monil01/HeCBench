CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp reference.cpp
	$(CXX) $(CXXFLAGS) main.cpp reference.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 8 2

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
