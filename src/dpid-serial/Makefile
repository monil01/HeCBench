CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
program = main
source = main.cpp kernels.cpp initialize.cpp oracle.cpp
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
%.o: %.cpp shared.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run run-smoke check
clean:
	rm -f main main.o kernels.o initialize.o oracle.o main-smoke accuracy
run: $(program)
	$(LAUNCHER) ./$(program) 640 480 0.5 100
main-smoke: $(source) shared.h Makefile
	$(CC) $(CFLAGS) -DDPID_SMOKE_ONLY $(source) -o $@ $(LDFLAGS)
run-smoke: main-smoke
	$(LAUNCHER) ./main-smoke 13 9 0.5 3
accuracy: accuracy.cpp kernels.cpp initialize.cpp oracle.cpp shared.h Makefile
	$(CC) $(CFLAGS) accuracy.cpp kernels.cpp initialize.cpp oracle.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy
