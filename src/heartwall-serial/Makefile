#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp
obj     = main.o kernel/kernel.o util/avi/avilib.o util/avi/avimod.o util/file/file.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall -I./util/avi -I./util/file -I./util/file/ -DOUTPUT -ffp-contract=off -fno-tree-vectorize

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS = -lm

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

kernel/kernel.o: kernel/kernel.h main.h

main.o: main.h util/file/file.h

%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 104
