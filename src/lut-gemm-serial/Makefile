CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
program = main
source = main.cpp initialize.cpp kernels.cpp oracle.cpp half.cpp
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
%.o: %.cpp half.h problem.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run run-smoke check
clean:
	rm -f main main.o initialize.o kernels.o oracle.o half.o main-smoke accuracy
run: $(program)
	$(LAUNCHER) ./$(program) 1 100
main-smoke: $(source) half.h problem.h Makefile
	$(CC) $(CFLAGS) -DLUT_GEMM_SMOKE_ONLY $(source) -o $@ $(LDFLAGS)
run-smoke: main-smoke
	$(LAUNCHER) ./main-smoke 1 3
accuracy: accuracy.cpp initialize.cpp kernels.cpp oracle.cpp half.cpp half.h problem.h Makefile
	$(CC) $(CFLAGS) accuracy.cpp initialize.cpp kernels.cpp oracle.cpp half.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy
