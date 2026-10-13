CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
.PHONY: all clean run smoke accuracy
all: main
main: main.o
	$(CC) $(CFLAGS) $< -o $@
main.o: main.cpp Makefile
	$(CC) $(CFLAGS) -c $< -o $@
accuracy: accuracy.cpp main.cpp
	$(CC) $(CFLAGS) accuracy.cpp -o accuracy
	./accuracy
run: main
	$(LAUNCHER) ./main --num_vector 4000 --num_field 90000 --num_iterations 10
smoke: main
	$(LAUNCHER) ./main --num_vector 17 --num_field 113 --num_iterations 3
clean:
	rm -f main main.o accuracy
