# Plain host-only AIDW; separate TUs keep every physical timed invocation.
CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = main.cpp kernels.cpp reference.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
LDFLAGS =
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp aidw.h
	$(CC) $(CFLAGS) -c $< -o $@
check: check.cpp kernels.o reference.o aidw.h
	$(CC) $(CFLAGS) check.cpp kernels.o reference.o -o $@ $(LDFLAGS)
clean:
	rm -f $(program) $(obj) check
run: $(program)
	$(LAUNCHER) ./$(program) 100 1 100
.PHONY: clean run
