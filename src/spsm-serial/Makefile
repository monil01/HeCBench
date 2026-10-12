CC        = g++
OPTIMIZE  ?= yes
program = main
source = main.cpp
obj = main.o
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@
%.o: %.cpp
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -rf $(program) $(obj)
run: $(program)
	./$(program) 64 8 512 3 1
