CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
DP ?= no
LAUNCHER ?=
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

main: main.o
	$(CC) $(CFLAGS) $< -o $@
main.o: main.cpp padding.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
accuracy: accuracy.cpp padding.h Makefile
	$(CC) $(CFLAGS) $< -o $@
check: accuracy
	./accuracy
run: main
	$(LAUNCHER) ./main -a 0.1
smoke: main
	$(LAUNCHER) ./main -a 0.1 -m 7 -n 9 -e 3 -w 1 -r 2
clean:
	rm -f main main.o accuracy
.PHONY: run smoke check clean
