CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -fno-lto
TARGET := main

.PHONY: all run clean

all: $(TARGET)

$(TARGET): main.o kernels.o
	$(CXX) $(CXXFLAGS) $^ -o $@ -fno-lto -lm

%.o: %.cpp kernels.h utils.h reference.h evidence.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

accuracy: accuracy.cpp kernels.o kernels.h utils.h reference.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernels.o -o $@ -fno-lto -lm

run: $(TARGET)
	./$(TARGET) 100

clean:
	rm -f $(TARGET) *.o
