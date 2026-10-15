CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp stats.cpp
obj     = main.o kernel.o stats.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
LDFLAGS = -lm

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h stats.h state_io.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) accuracy

run: $(program)
	$(LAUNCHER) ./$(program)

accuracy: accuracy.cpp stats.cpp stats.h
	$(CC) $(CFLAGS) accuracy.cpp stats.cpp -o $@ $(LDFLAGS)

check: accuracy
	./accuracy

.PHONY: run clean check
