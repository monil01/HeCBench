CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
CXXFLAGS += -fno-lto
LAUNCHER ?=

program = main
obj = main.o kernel.o reference.o capture.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp kernel.h reference.h capture.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

accuracy: accuracy.o kernel.o reference.o capture.o
	$(CXX) $(CXXFLAGS) $^ -o $@

clean:
	rm -f $(program) accuracy $(obj) accuracy.o

run: $(program)
	$(LAUNCHER) ./$(program) 2 224 224 100
