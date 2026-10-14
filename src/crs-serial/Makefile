#===============================================================================
# Auto-generated serial Makefile (derived from -omp).
#===============================================================================

CC        = g++
OPTIMIZE  = yes
DEBUG     = no
OUTPUT    = no
LAUNCHER  =

program = main
source  = utils.cpp galois.cpp jerasure.cpp GCRSMatrix.cpp main.cpp
obj     = utils.o galois.o jerasure.o GCRSMatrix.o main.o

CFLAGS  := $(EXTRA_CFLAGS) -std=c++17 -Wall

ifeq ($(OUTPUT),yes)
  CFLAGS += -DDUMP
endif

ifeq ($(DEBUG),yes)
  CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif

LDFLAGS =

$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)

%.o: %.cpp utils.h GCRSMatrix.h galois.h jerasure.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

clean:
	rm -f $(program) $(obj) kernels.o

main.o: kernels.cpp

run: $(program)
	$(LAUNCHER) ./$(program) 10 10
