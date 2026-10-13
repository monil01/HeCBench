CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
program = main
obj = main.o rle.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp rle.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run check
clean:
	rm -f main main.o rle.o accuracy
run: $(program)
	$(LAUNCHER) ./$(program) --i=1000
accuracy: accuracy.cpp rle.cpp rle.h
	$(CC) $(CFLAGS) accuracy.cpp rle.cpp -o $@
check: accuracy
	./accuracy
