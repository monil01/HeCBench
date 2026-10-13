CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = cbow.cpp word2vec.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -ffp-contract=off
ifeq ($(DEBUG),yes)
  CFLAGS += -g -DDEBUG
endif
ifeq ($(OPTIMIZE),yes)
  CFLAGS += -O3
endif
$(program): $(obj) Makefile
	$(CC) $(CFLAGS) $(obj) -o $@ $(EXTRA_LDFLAGS)
%.o: %.cpp cbow.h Makefile
	$(CC) $(CFLAGS) -c $< -o $@
clean:
	rm -f $(program) $(obj) accuracy
run: $(program)
	$(LAUNCHER) ./$(program) -train text8 -output vectors.bin -cbow 1 -size 200 \
        -window 8 -negative 25 -hs 0 -sample 1e-4 -threads 20 -binary 1 -iter 15
accuracy: accuracy.cpp cbow.cpp cbow.h
	$(CC) $(CFLAGS) accuracy.cpp -o $@
check: accuracy
	./accuracy
.PHONY: clean run check
