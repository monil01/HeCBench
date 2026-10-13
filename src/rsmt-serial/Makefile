CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
.PHONY: all clean run smoke accuracy
all: main
main: main.cpp Makefile
	$(CC) $(CFLAGS) main.cpp -o $@
run: main
	$(LAUNCHER) ./main newblue7.kraftwerk70.3d.80.20.82.m8.gr
smoke: main
	$(LAUNCHER) ./main smoke.gr
accuracy: accuracy.cpp main.cpp
	$(CC) $(CFLAGS) accuracy.cpp -o accuracy
	./accuracy
clean:
	rm -f main accuracy
