CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
program = main
source = main.cpp initialize.cpp backward.cpp oracle.cpp half.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp problem.h half.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run run-smoke check
clean:
	rm -f main main.o initialize.o backward.o oracle.o half.o main-smoke accuracy
run: $(program)
	$(LAUNCHER) ./$(program) 100
main-smoke: $(source) problem.h half.h Makefile
	$(CC) $(CFLAGS) -DCROSS_ENTROPY_SMOKE_ONLY $(source) -o $@ $(LDFLAGS)
run-smoke: main-smoke
	$(LAUNCHER) ./main-smoke 3
accuracy: accuracy.cpp initialize.cpp backward.cpp oracle.cpp half.cpp problem.h half.h Makefile
	$(CC) $(CFLAGS) accuracy.cpp initialize.cpp backward.cpp oracle.cpp half.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy
