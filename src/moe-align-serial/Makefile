CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g -DDEBUG
endif
main: main.o
	$(CXX) $(CXXFLAGS) $< -o $@
main.o: main.cpp Makefile
	$(CXX) $(CXXFLAGS) -c $< -o $@
.PHONY: clean run smoke check
clean:
	rm -f main main.o accuracy
run: main
	$(LAUNCHER) ./main 100000
smoke: main
	$(LAUNCHER) ./main 1
check:
	$(CXX) $(CXXFLAGS) accuracy.cpp -o accuracy
	./accuracy
