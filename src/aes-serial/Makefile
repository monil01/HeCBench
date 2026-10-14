CC = g++
OPTIMIZE = yes
LAUNCHER =

program = main
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -I../include -ffp-contract=off
LDFLAGS =

ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

$(program): main.cpp aes.h kernels.cpp reference.cpp utils.cpp bitmap_guard.h ../include/SDKBitMap.h
	$(CC) $(CFLAGS) main.cpp -o $(program) $(LDFLAGS)

clean:
	rm -f $(program)

run: $(program)
	$(LAUNCHER) ./$(program) 100 0 ../urng-sycl/URNG_Input.bmp
