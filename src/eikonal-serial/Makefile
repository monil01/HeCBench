CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(DEBUG),yes)
CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
main: main.cpp Makefile
	$(CC) $(CFLAGS) main.cpp -o $@ $(EXTRA_LDFLAGS)
clean:
	rm -f main main-sanitize output.nrrd
run: main
	$(LAUNCHER) ./main -s 512
.PHONY: clean run
