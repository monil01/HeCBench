CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -pedantic
CXXFLAGS += -ffp-contract=off -fno-lto
LAUNCHER ?=

program = main

$(program): main.o sddmmSerial.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

main.o: main.cpp sddmmSerial.hpp ../sddmm-batch-cuda/utils.h Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

sddmmSerial.o: sddmmSerial.cpp sddmmSerial.hpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

all: $(program)

run: $(program)
	$(LAUNCHER) ./$(program) 32 1024 1024 1024 1024 1000 1
	$(LAUNCHER) ./$(program) 32 4096 4096 4096 4096 1000 0

clean:
	rm -f $(program) main.o sddmmSerial.o

.PHONY: all run clean
