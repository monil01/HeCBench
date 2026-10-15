CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source = main.cpp chi2.cpp capture.cpp
obj = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
LDFLAGS =

ifeq ($(DEBUG),yes)
  CFLAGS += -g
  LDFLAGS += -g
endif

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

all: $(program)

%.o: %.cpp chi2.hpp reference.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 4000 400000 2000 2000 256 1000

check: check.cpp source_cpu.cpp chi2.cpp capture.cpp chi2.hpp reference.h
	$(CC) $(CFLAGS) check.cpp source_cpu.cpp chi2.cpp capture.cpp -o $@

.PHONY: all run clean
