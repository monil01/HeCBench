CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp reference.cpp common.cpp evidence.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -fno-lto -ffp-contract=off
LDFLAGS =

all: $(program)

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp kernel.h reference.h common.h evidence.h
	$(CC) $(CFLAGS) -c $< -o $@

accuracy: accuracy.o kernel.o reference.o common.o evidence.o
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -f $(program) accuracy $(obj) accuracy.o

run: $(program)
	$(LAUNCHER) ./$(program) 1 12288 1000
	$(LAUNCHER) ./$(program) 1024 12288 1000
