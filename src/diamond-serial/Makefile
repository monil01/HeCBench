CXX = g++
CC = gcc
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
# Prefer the recovered exact original dataset when shared input is absent.
recovered_data = ../../.porting-state/porting_logs/diamond-serial/standard-data
DMND_PATH ?= $(if $(wildcard $(recovered_data)/long.fastq.gz),$(recovered_data),../diamond-sycl)
include sources.mk
sources = $(filter-out app/util/tinythread.cpp,$(app_sources)) masking.cpp
objects = $(sources:.cpp=.o)
objects := $(objects:.c=.o)
CPPFLAGS += -Iapp -include stdint.h -include limits.h
CXXFLAGS += -std=c++17 -Wall $(EXTRA_CFLAGS)
CFLAGS += -std=c11 -Wall $(EXTRA_CFLAGS)
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3 -fno-tree-vectorize -fno-tree-slp-vectorize
CFLAGS += -O3 -fno-tree-vectorize -fno-tree-slp-vectorize
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
CFLAGS += -g
endif
LDLIBS += -lz
.PHONY: all run test check clean
all: main
main: $(objects)
	$(CXX) $(objects) $(LDFLAGS) $(LDLIBS) -o $@
accuracy: accuracy.o $(filter-out app/run/main.o,$(objects))
	$(CXX) $^ $(LDFLAGS) $(LDLIBS) -o $@
check: accuracy
	./accuracy
%.o: %.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@
run: main
	$(LAUNCHER) ./main blastx -q $(DMND_PATH)/long.fastq.gz -d $(DMND_PATH)/ARDB.dmnd -o long_cur.m8 --tmpdir /dev/shm -p1
test: main
	$(LAUNCHER) ./main blastx -q $(DMND_PATH)/short.fastq.gz -d $(DMND_PATH)/ARDB.dmnd -o short_cur.m8 --tmpdir /dev/shm -p1
clean:
	$(RM) main accuracy accuracy.o accuracy.d $(objects) $(objects:.o=.d)
-include $(objects:.o=.d)
