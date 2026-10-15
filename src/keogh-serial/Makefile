CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernels.cpp
obj     = main.o kernels.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -I../keogh-cuda -fno-lto -fno-tree-vectorize -fno-tree-slp-vectorize
LDFLAGS = -lm

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernels.h state_io.h ../keogh-cuda/reference.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 256 20000000 100

.PHONY: clean run check
check:
	python3 check/gates.py
