CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -I.
LAUNCHER ?=

program = main
obj = main.o utils.o kernels.o

.PHONY: all clean test run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

%.o: %.cpp lebesgue.h reference.h
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

test: $(program)
	./$(program) 501 2

run: $(program)
	$(LAUNCHER) ./$(program) 1000000 2
