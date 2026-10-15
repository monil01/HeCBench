CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp
obj     = main.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS :=

all: $(program)

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp reference.h evidence.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 32 1 6 32 32 5 100
	$(LAUNCHER) ./$(program) 32 6 16 14 14 5 100
	$(LAUNCHER) ./$(program) 32 96 256 26 26 5 100

accuracy: accuracy.cpp main.cpp reference.h evidence.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@
