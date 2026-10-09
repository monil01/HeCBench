CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
LAUNCHER ?=

program = main
obj = main.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 256 256 1024 10
