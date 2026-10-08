CXX ?= g++
CXXFLAGS ?= -O2 -std=c++11 -Wall -Wextra
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp reference.h
	$(CXX) $(CXXFLAGS) main.cpp -o $@

run: $(TARGET)
	./$(TARGET) 1 4 32 32 6 6 1

clean:
	rm -f $(TARGET) *.o
