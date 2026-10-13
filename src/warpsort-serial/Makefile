CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
obj = main.o warpsort.o
main: $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp warpsort.h
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run
clean:
	rm -f main $(obj)
run: main
	$(LAUNCHER) ./main 1000
