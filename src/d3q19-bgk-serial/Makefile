CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Wno-unused-parameter -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
main: main.o
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)
main.o: main.cpp kernels.h
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f main main.o accuracy-test
run: main
	$(LAUNCHER) ./main 128
smoke: main
	$(LAUNCHER) ./main 6
accuracy-test: accuracy_test.cpp main.cpp kernels.h
	$(CC) $(CFLAGS) accuracy_test.cpp -o $@ $(LDFLAGS)
check: accuracy-test
	./accuracy-test
regression: accuracy-test
	./accuracy-test --regression
.PHONY: clean run smoke check regression
