CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: $(TARGET)
	./$(TARGET) 2 100000

clean:
	rm -f $(TARGET) *.o
