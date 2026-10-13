CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g
endif
obj = main.o voxelization.o
main: $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp voxelization.h
	$(CC) $(CFLAGS) -c $< -o $@
.PHONY: clean run check
clean:
	rm -f main $(obj) accuracy .accuracy-smoke.bin
run: main
	$(LAUNCHER) ./main data/test/ 100000
accuracy: accuracy.cpp voxelization.cpp voxelization.h
	$(CC) $(CFLAGS) accuracy.cpp voxelization.cpp -o $@ $(LDFLAGS)
check: accuracy
	./accuracy .accuracy-smoke.bin data/test/291e7331922541cea98122b607d24831.bin data/test/3615d82e7e8546fea5f181157f42e30b.bin
