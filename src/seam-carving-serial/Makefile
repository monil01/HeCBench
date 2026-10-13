CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
ifeq ($(OPTIMIZE),yes)
CFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CFLAGS += -g -DDEBUG
endif
main: main.o
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)
main.o: main.cpp carver.h stb_image.h stb_image_write.h
	$(CC) $(CFLAGS) -c $< -o $@
accuracy: accuracy.cpp carver.h stb_image.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@ $(LDFLAGS)
check: run accuracy
	./accuracy Broadway_tower.jpg
Broadway_tower.jpg:
	curl -fL https://hecbench-geekdude.s3.amazonaws.com/files/md5/02/f1d1d3e6b5abad1b05b69ca0f04db4 -o image.tar.gz
	printf '%s\n' '02f1d1d3e6b5abad1b05b69ca0f04db4  image.tar.gz' | md5sum -c -
	tar -xzf image.tar.gz Broadway_tower.jpg
run: main Broadway_tower.jpg
	$(LAUNCHER) ./main Broadway_tower.jpg 100 -u
clean:
	rm -f main main.o accuracy resized.bmp
.PHONY: run clean check
