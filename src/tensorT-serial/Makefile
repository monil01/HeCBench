CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
LAUNCHER ?=

program = main
obj = main.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100

accuracy: accuracy.cpp main.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
