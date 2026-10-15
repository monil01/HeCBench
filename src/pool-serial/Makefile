CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
override CXXFLAGS += -Wno-unused-parameter -fno-fast-math -ffp-contract=off -fno-lto
TARGET = main

all: $(TARGET)

objects = main.o kernel.o source_cpu.o capture.o

$(TARGET): $(objects)
	$(CXX) $(CXXFLAGS) $(objects) -o $@

%.o: %.cpp pool.h process.h reference.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

run: $(TARGET)
	$(LAUNCHER) ./$(TARGET) 128 48 224 224 54 54 100

accuracy: accuracy.cpp kernel.cpp source_cpu.cpp pool.h process.h reference.h
	$(CXX) $(CXXFLAGS) accuracy.cpp kernel.cpp source_cpu.cpp -o $@

clean:
	rm -f $(TARGET) *.o
