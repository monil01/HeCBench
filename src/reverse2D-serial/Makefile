CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra
TARGET := main

.PHONY: all run clean
all: $(TARGET)

$(TARGET): main.cpp Makefile
	$(CXX) $(CXXFLAGS) main.cpp -o $@

run: $(TARGET)
	./$(TARGET) 256 192 3

clean:
	rm -f $(TARGET) *.o
