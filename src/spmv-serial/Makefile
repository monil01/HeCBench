CC = g++
CFLAGS = -std=c++17 -Wall -Wextra -O3
program = main

.PHONY: all clean run
all: $(program)

$(program): main.cpp Makefile
	$(CC) $(CFLAGS) main.cpp -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) 4096 64 3
