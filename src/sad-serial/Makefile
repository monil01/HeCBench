CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.cpp bitmap_image.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET) data/coins.bmp data/coin.bmp 100

clean:
	rm -f $(TARGET) *.o
