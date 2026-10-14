#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.c
obj     = main.o kernel/kernel_wrapper.o kernel/kernel2_wrapper.o util/num/num.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -fno-tree-vectorize -I. -I./kernel -I./util/num

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS = -lm

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) file ../data/b+tree/mil.txt command ../data/b+tree/command.txt
