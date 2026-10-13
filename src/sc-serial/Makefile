ifeq ($(origin CC),default)
CC = g++
endif
CC ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
DP ?= no
LAUNCHER ?=
program = main
obj = main.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
ifeq ($(DP),yes)
CFLAGS += -DDYNAMIC_PARTITION
endif
.PHONY: clean run smoke
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
main.o: main.cpp Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj)
run: $(program)
	$(LAUNCHER) ./$(program) -a 0.1
smoke: $(program)
	$(LAUNCHER) ./$(program) -a 0.1 -n 16385 -w 1 -r 2
