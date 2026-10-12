CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra

program = main

$(program): main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) -n=4096 -iterations=1
