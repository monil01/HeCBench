CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = main.cpp
obj = main.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(EXTRA_LDFLAGS)
%.o: %.cpp Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj)
run: $(program)
	$(LAUNCHER) ./$(program) 100000 100
.PHONY: clean run
