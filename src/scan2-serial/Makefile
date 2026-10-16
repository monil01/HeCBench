CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
all: main
main: main.o scan.o capture.o
	$(CC) $(CFLAGS) $^ -o $@
accuracy: accuracy.o scan.o
	$(CC) $(CFLAGS) $^ -o $@
%.o: %.cpp scan.h capture.h
	$(CC) $(CFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main 1000 33554432 256
check: accuracy
	./accuracy
clean:
	rm -f main accuracy main.o scan.o accuracy.o capture.o
.PHONY: all run check clean
