CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = main.cpp Filter.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp Filter.h Raster.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj) accuracy
run: $(program)
	$(LAUNCHER) ./$(program) example.txt
accuracy: accuracy.cpp Filter.cpp Filter.h Raster.h
	$(CC) $(CFLAGS) accuracy.cpp Filter.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy
.PHONY: clean run check
