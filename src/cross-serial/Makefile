CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp kernel.cpp source_cpu.cpp capture.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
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

%.o: %.cpp cross.h
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) check $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 10000000 100

check: check.cpp kernel.o source_cpu.o cross.h
	$(CC) $(CFLAGS) check.cpp kernel.o source_cpu.o -o $@
