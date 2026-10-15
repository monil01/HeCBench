CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp filter.cpp state_io.cpp
obj     = main.o filter.o state_io.o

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

%.o: %.cpp filter.h state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 8192 2000 9 100
