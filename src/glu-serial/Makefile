CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernel.cpp evidence.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-lto -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@

%.o: %.cpp kernel.h reference.h evidence.h
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.o kernel.o evidence.o
	$(CC) $(CFLAGS) $^ -o $@

clean:
	rm -f $(program) accuracy $(obj) accuracy.o

run: $(program)
	$(LAUNCHER) ./$(program) 3 1024 100
