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
obj = main.o apsp.o
main: $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp apsp.h
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run fetch-data
clean:
	rm -f main $(obj)
run: main
	$(LAUNCHER) ./main CollegeMsg.egr 1000
fetch-data:
	curl --fail --location --retry 2 --output CollegeMsg.egr https://userweb.cs.txstate.edu/~burtscher/research/ECL-APSP/CollegeMsg.egr
