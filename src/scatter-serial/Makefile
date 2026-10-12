CC = g++
CFLAGS = -std=c++17 -Wall -Wextra -O3
program = main

all: $(program)

$(program): main.cpp
	$(CC) $(CFLAGS) $< -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) 100000 10
