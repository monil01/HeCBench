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

main: main.o
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)
main.o: main.cpp reference.h
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f main main.o accuracy-test
run: main
	$(LAUNCHER) ./main 3072 768 10 1
	$(LAUNCHER) ./main 768 3072 10 1
	$(LAUNCHER) ./main 3072 768 10000 0
	$(LAUNCHER) ./main 768 3072 10000 0
smoke: main
	$(LAUNCHER) ./main 33 7 10 1
	$(LAUNCHER) ./main 7 33 10 1
accuracy-test: accuracy_test.cpp main.cpp reference.h
	$(CC) $(CFLAGS) accuracy_test.cpp -o $@ $(LDFLAGS)
check: accuracy-test
	./accuracy-test
.PHONY: clean run smoke check
