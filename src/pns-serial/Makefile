CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-tree-vectorize -fno-tree-slp-vectorize -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
main: main.o
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)
main.o: main.cpp petri_kernel.cpp rand_gen.cpp randomc.h petri.h
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f main main.o rand_gen.o petri_kernel.o
run: main
	$(LAUNCHER) ./main 22 100000 1000000
.PHONY: clean run
