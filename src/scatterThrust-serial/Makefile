CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o kernel.o source_cpu.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
LDFLAGS :=

all: $(program)

accuracy: accuracy.o kernel.o source_cpu.o
	$(CC) $(CFLAGS) $^ -o $@

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp scatter.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 10000000 100
