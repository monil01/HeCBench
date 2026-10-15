CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -ffp-contract=off
LDFLAGS ?= -lm
TARGET = main

all: $(TARGET)

$(TARGET): main.o kernel.o observe.o
	$(CXX) $(CXXFLAGS) main.o kernel.o observe.o -o $@ $(LDFLAGS)

%.o: %.cpp lomb.hpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	$(LAUNCHER) ./$(TARGET) 100

check: check.cpp source_cpu.cpp kernel.cpp lomb.hpp ../lombscargle-omp/main.cpp
	$(CXX) $(CXXFLAGS) -Wno-unknown-pragmas check.cpp source_cpu.cpp kernel.cpp -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET) *.o

.PHONY: all run clean
