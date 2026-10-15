#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
LAUNCHER  =

program = main
source  = main.cpp
obj     = main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp state_io.h
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) accuracy check_state $(obj)

accuracy: accuracy.cpp main.cpp state_io.h math_oracle.cpp math_oracle.h
	$(CC) $(CFLAGS) accuracy.cpp math_oracle.cpp -o $@

check_state: check_state.cpp math_oracle.cpp math_oracle.h
	$(CC) $(CFLAGS) check_state.cpp math_oracle.cpp -o $@

run: $(program)
	$(LAUNCHER) ./$(program) 

.PHONY: clean run
