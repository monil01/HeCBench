CXX ?= g++
CXXFLAGS ?= -O3 -std=c++11 -Wall -Wextra -ffp-contract=off
TARGET := main

.PHONY: all run check clean

all: $(TARGET)

$(TARGET): main.cpp kernel.cpp source_cpu.cpp damage.h
	$(CXX) $(CXXFLAGS) main.cpp kernel.cpp source_cpu.cpp -o $@ -lm

check: check.cpp kernel.cpp source_cpu.cpp damage.h
	$(CXX) $(CXXFLAGS) check.cpp kernel.cpp source_cpu.cpp -o $@ -lm

run: $(TARGET)
	./$(TARGET) 50000000 1000

clean:
	rm -f $(TARGET) check *.o
