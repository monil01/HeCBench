CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off -fno-tree-vectorize -fno-tree-slp-vectorize
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
objects = kernels.o common.o verify.o
all: main
main: lud.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
accuracy: accuracy.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
fullcheck: fullcheck.o $(objects)
	$(CC) $(CFLAGS) $^ -o $@
%.o: %.cpp lud.h common.h
	$(CC) $(CFLAGS) -c $< -o $@
run: main
	$(LAUNCHER) ./main -s 8192
check: accuracy
	./accuracy
clean:
	rm -f main accuracy fullcheck lud.o accuracy.o fullcheck.o $(objects)
.PHONY: all run check clean
