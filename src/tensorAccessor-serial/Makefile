CC = g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
program = main

$(program): main.cpp
	$(CC) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) 8192 8192 1000
