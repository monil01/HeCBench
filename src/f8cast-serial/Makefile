CXX ?= g++
CFLAGS ?= -O3 -std=c++17 -Wall -Wextra

program = main

$(program): main.cpp
	$(CXX) $(CFLAGS) $< -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) 100000 10
