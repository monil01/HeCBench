CC = g++
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -O3 -fno-lto
program = main

all: $(program)

$(program): main.cpp kernel.cpp audit.cpp kernel.h audit.h reducer.h TensorInfo.h
	$(CC) $(CFLAGS) main.cpp kernel.cpp audit.cpp -o $@

clean:
	rm -f $(program)

run: $(program)
	./$(program) 10000000 100
