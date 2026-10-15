CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
LAUNCHER ?=

program = main
obj = main.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp ImgPixel.hpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 7680 4320 256 100

accuracy: accuracy.cpp main.cpp ImgPixel.hpp source_fractal.hpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@

test: accuracy
	./accuracy --fixtures
