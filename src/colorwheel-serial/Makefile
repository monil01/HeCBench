CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp compute_color.hpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 10 4096 100

accuracy: accuracy.cpp main.cpp compute_color.hpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@ $(LDFLAGS)

test: accuracy
	./accuracy --fixtures

clean:
	rm -f $(TARGET) *.o
