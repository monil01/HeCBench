CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.cpp kernel.cpp capture.cpp kernel.h reference.h capture.h
	$(CXX) $(CXXFLAGS) -fno-lto main.cpp kernel.cpp capture.cpp -o $@ $(LDFLAGS)

accuracy: accuracy.cpp kernel.cpp kernel.h
	$(CXX) $(CXXFLAGS) -fno-lto accuracy.cpp kernel.cpp -o $@ $(LDFLAGS)

run: $(TARGET)
	./$(TARGET) 128 128 128 100 1
	./$(TARGET) 512 512 512 100 0

clean:
	rm -f $(TARGET) accuracy *.o

.PHONY: all run clean
