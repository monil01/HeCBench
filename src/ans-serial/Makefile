CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Iinclude
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
SOURCES := $(wildcard src/*.cc)
OBJECTS := $(patsubst src/%.cc,bin/%.o,$(SOURCES))
LIB_SOURCES := $(filter-out src/main.cc,$(SOURCES))
HEADERS := $(wildcard include/*.h)
bin/main: $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $@
bin/%.o: src/%.cc $(HEADERS) | bin
	$(CXX) $(CXXFLAGS) -c $< -o $@
bin:
	mkdir -p bin
accuracy: accuracy.cpp $(LIB_SOURCES) $(HEADERS)
	$(CXX) $(CXXFLAGS) accuracy.cpp $(LIB_SOURCES) -o $@
check: accuracy
	./accuracy
run: bin/main
	$(LAUNCHER) ./bin/main 10
clean:
	rm -f $(OBJECTS) bin/main accuracy
.PHONY: check run clean
