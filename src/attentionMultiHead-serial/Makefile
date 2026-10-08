CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 1 2 4 64 5

clean:
	rm -f $(TARGET) *.o
