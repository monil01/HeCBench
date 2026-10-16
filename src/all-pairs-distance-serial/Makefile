CC = gcc
program = main
CFLAGS := -Wall -O3
CFLAGS += -fno-lto

$(program): main.c kernel.c hamming.h
	$(CC) $(CFLAGS) main.c kernel.c -o $(program)

clean:
	rm -rf $(program)

run: $(program)
	./$(program) 10000

accuracy: accuracy.c main.c kernel.c hamming.h
	$(CC) $(CFLAGS) accuracy.c kernel.c -o $@

check: accuracy
	./accuracy
