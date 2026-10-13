CC = g++
OPTIMIZE = yes
DEBUG = no
DUMP = no
LAUNCHER =
program = main
source = main.cpp utils.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off
LDFLAGS :=
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
ifeq ($(DUMP),yes)
  CFLAGS += -DDUMP
endif
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp kernels.hpp iteration.hpp flame.hpp precision.hpp
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj)
run: $(program)
	$(LAUNCHER) ./$(program) 1000
.PHONY: clean run
