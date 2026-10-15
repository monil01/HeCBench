CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernel.cpp capture.cpp
obj     = main.o kernel.o capture.o

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-fast-math -ffp-contract=off -fno-lto

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS :=

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h capture.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 100

accuracy: accuracy.cpp kernel.cpp kernel.h
	$(CC) $(CFLAGS) accuracy.cpp kernel.cpp -o $@
