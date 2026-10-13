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
main-double: main.cpp
	$(CC) $(CFLAGS) -DDOUBLE_PRECISION $< -o $@ $(LDFLAGS)
smoke-main: main.cpp
	$(CC) $(CFLAGS) -DN=8 -DBATCH_SIZE=8 $< -o $@ $(LDFLAGS)
accuracy-test: accuracy_test.cpp main.cpp
	$(CC) $(CFLAGS) accuracy_test.cpp -o $@ $(LDFLAGS)
accuracy-test-double: accuracy_test.cpp main.cpp
	$(CC) $(CFLAGS) -DDOUBLE_PRECISION accuracy_test.cpp -o $@ $(LDFLAGS)
smoke-double: main.cpp
	$(CC) $(CFLAGS) -DDOUBLE_PRECISION -DN=8 -DBATCH_SIZE=8 $< -o $@ $(LDFLAGS)
clean:
	rm -f main main.o main-double smoke-main smoke-double accuracy-test accuracy-test-double
run: main
	$(LAUNCHER) ./main 1000
smoke: smoke-main
	$(LAUNCHER) ./smoke-main 3
check: accuracy-test accuracy-test-double smoke-double
	./accuracy-test
	./accuracy-test-double
	./smoke-double 3
.PHONY: clean run smoke check
