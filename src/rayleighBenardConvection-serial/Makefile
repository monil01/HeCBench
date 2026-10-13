CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
obj = main.o convection.o
main: $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp convection.h
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run
clean:
	rm -f main $(obj)
run: main
	$(LAUNCHER) ./main 1000
