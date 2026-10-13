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
main.o: main.cpp layer.h kernels.h mnist.h
	$(CC) $(CFLAGS) -c $< -o $@
accuracy-test: accuracy_test.cpp main.cpp layer.h kernels.h mnist.h
	$(CC) $(CFLAGS) accuracy_test.cpp -o $@ $(LDFLAGS)
fixture-generator: fixture_generator.cpp
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)
run: main
	$(LAUNCHER) ./main ./data 2
smoke: main fixture-generator
	./fixture-generator ./smoke-fixture
	$(LAUNCHER) ./main ./smoke-fixture 1
check: accuracy-test fixture-generator
	./fixture-generator ./smoke-fixture
	./accuracy-test
clean:
	rm -f main main.o accuracy-test fixture-generator
.PHONY: clean run smoke check
