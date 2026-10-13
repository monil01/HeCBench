CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
obj = main.o svm.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wno-unused-result -ffp-contract=off
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
LDFLAGS := $(EXTRA_LDFLAGS)
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
main.o: main.cpp driver.c svm.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
svm.o: svm.cpp svm.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj) main-sanitize
run: $(program)
	$(LAUNCHER) ./$(program) -v 10 gisette_scale
.PHONY: clean run
