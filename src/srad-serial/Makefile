CXX       ?= g++
OPTIMIZE  ?= yes
DEBUG     ?= no
LAUNCHER  ?=

program = main
sources = main.cpp util/graphics/graphics.c util/graphics/resize.c
objects = $(sources:=.o)

CXXFLAGS := $(EXTRA_CXXFLAGS) -std=c++11 -Wall
LDFLAGS  := -lm

ifeq ($(DEBUG),yes)
  CXXFLAGS += -g
endif
ifeq ($(OPTIMIZE),yes)
  CXXFLAGS += -O3
endif

$(program): $(objects)
	$(CXX) $(CXXFLAGS) $(objects) -o $@ $(LDFLAGS)

%.cpp.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.c.o: %.c
	$(CXX) $(CXXFLAGS) -x c++ -c $< -o $@

clean:
	rm -f $(program) $(objects) image_out.pgm

run: $(program)
	$(LAUNCHER) ./$(program) 10 0.5 128 128
