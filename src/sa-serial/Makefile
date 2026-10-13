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
obj = main.o suffix_array.o
main: $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp suffix_array.h
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run
clean:
	rm -f main $(obj)
genome.txt: fetch_genome.sh
	sh fetch_genome.sh
run: main genome.txt
	$(LAUNCHER) ./main genome.txt 1000000 100
