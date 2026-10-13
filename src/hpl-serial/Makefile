CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
.PHONY: all clean run check
all: main
main: main.cpp
	$(CC) $(CFLAGS) $< -o $@ $(EXTRA_LDFLAGS)
run: main
	$(LAUNCHER) ./main
check: main
	./main --self-test
clean:
	rm -f main
