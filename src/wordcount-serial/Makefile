CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall
LAUNCHER ?=

program = main
obj = main.o wc.o

.PHONY: all clean run

all: $(program)

$(program): $(obj)
	$(CXX) $(CXXFLAGS) $(obj) -o $@

main.o: ../wordcount-sycl/main.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

wc.o: wc.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 10
