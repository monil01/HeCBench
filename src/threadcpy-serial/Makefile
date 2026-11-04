CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fno-lto
LAUNCHER ?=

program = main
obj = main.o kernel.o audit.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp kernel.h audit.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100
