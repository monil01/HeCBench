CXX = g++
CPPFLAGS += $(EXTRA_CPPFLAGS)
CXXFLAGS ?= -O3 -std=c++17 -Wall -ffp-contract=off
CXXFLAGS += $(EXTRA_CFLAGS)
LDLIBS += -lm
objects = main.o kernel/kernel_wrapper.o util/file/file.o util/num/num.o
.PHONY: all clean run
all: main
main: $(objects)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@
%.o: %.c
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
$(objects): common.h
main.o: util/file/file.h util/num/num.h kernel/kernel_wrapper.h
kernel/kernel_wrapper.o: $(wildcard kernel/*.c kernel/*.h)
util/file/file.o: util/file/file.h
run: main
	./main -time 100
clean:
	$(RM) main $(objects) output.txt
