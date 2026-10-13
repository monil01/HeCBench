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
main.o: main.cpp
	$(CC) $(CFLAGS) -c $< -o $@
smoke-main: smoke.cpp main.cpp
	$(CC) $(CFLAGS) smoke.cpp -o $@ $(LDFLAGS)
accuracy-test: accuracy_test.cpp main.cpp
	$(CC) $(CFLAGS) accuracy_test.cpp -o $@ $(LDFLAGS)
clean:
	rm -f main main.o smoke-main accuracy-test rank1-accuracy
run: main
	$(LAUNCHER) ./main 100
smoke: smoke-main
	$(LAUNCHER) ./smoke-main
rank1-accuracy: rank1_accuracy.cpp main.cpp
	$(CC) $(CFLAGS) rank1_accuracy.cpp -o $@
check: accuracy-test rank1-accuracy
	./accuracy-test
	./rank1-accuracy
shape-check: accuracy-test
	./accuracy-test --standard-shape
.PHONY: clean run smoke check shape-check
