CC = g++
OPTIMIZE = yes
DEBUG = no
LAUNCHER =
program = main
source = main.cpp logan.cpp
obj = $(source:.cpp=.o)
CFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(DEBUG),yes)
 CFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
 CFLAGS += -O3
endif
$(program): $(obj)
	$(CC) $(CFLAGS) $(obj) -o $@ $(LDFLAGS)
%.o: %.cpp logan.h
	$(CC) $(CFLAGS) -c $< -o $@
accuracy: accuracy.cpp logan.cpp logan.h
	$(CC) $(CFLAGS) accuracy.cpp logan.cpp -o $@ $(LDFLAGS)
clean:
	rm -f main accuracy $(obj)
demo: $(program)
	./$(program) inputs/example.txt 17 21 1
inputs/100k.txt:
	sh fetch-inputs.sh
run: $(program) inputs/100k.txt
	$(LAUNCHER) ./$(program) inputs/100k.txt 17 100 1
.PHONY: clean demo run
