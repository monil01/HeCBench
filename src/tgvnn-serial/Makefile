CC = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
program = main
source = main.cpp ra.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(EXTRA_LDFLAGS)
%.o: %.cpp ra.h float2math.h spectral.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj) pincat_recon.ra
run: $(program)
	$(LAUNCHER) ./$(program)
.PHONY: clean run
