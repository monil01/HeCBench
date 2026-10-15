CC        = g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
source  = main.cpp kernel.cpp source_cpu.cpp validate.cpp observe.cpp
obj     = $(source:.cpp=.o)

CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Wno-unknown-pragmas -ffp-contract=off

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS :=

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp rotate.hpp Makefile
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -rf $(program) $(obj)

run: $(program)
	$(LAUNCHER) ./$(program) 5000 100

check: check.cpp kernel.cpp source_cpu.cpp validate.cpp rotate.hpp
	$(CC) $(CFLAGS) check.cpp kernel.cpp source_cpu.cpp validate.cpp -o $@

.PHONY: run clean
