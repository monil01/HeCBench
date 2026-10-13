CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): main.o
	$(CC) $(CFLAGS) main.o -o $@ $(EXTRA_LDFLAGS)
main.o: main.cpp EGS.h host_types.h init.cpp media.cpp kernels.cpp transport.cpp output.c bmp.c Makefile
	$(CC) $(CFLAGS) -c main.cpp -o $@
clean:
	rm -f main main.o accuracy sanitizer *.bmp count_*.bin energy_*.bin
run: $(program)
	$(LAUNCHER) ./$(program)
smoke: $(program)
	$(LAUNCHER) ./$(program) --smoke
accuracy: accuracy.cpp main.cpp EGS.h host_types.h init.cpp media.cpp kernels.cpp transport.cpp output.c bmp.c
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(EXTRA_LDFLAGS)
check: accuracy
	./accuracy
data:
	curl -fL --retry 2 https://hecbench-geekdude.s3.amazonaws.com/files/md5/c8/b24576e18d0a0108c9ee4d9debea8f -o data.tar.gz
	printf '%s\n' 'c8b24576e18d0a0108c9ee4d9debea8f  data.tar.gz' | md5sum -c -
	tar -xzf data.tar.gz
.PHONY: clean run smoke check data
