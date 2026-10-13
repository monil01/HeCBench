CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -ffp-contract=off
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
smoke-main: main.cpp
	$(CXX) $(CXXFLAGS) -DSSM_BATCH=2 -DSSM_DIM=3 -DSSM_SEQ_LEN=513 $< -o $@
accuracy: accuracy.cpp main.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
check: accuracy
	./accuracy
check-standard-samples: accuracy
	./accuracy --standard-samples
run: main
	$(LAUNCHER) ./main 1000
smoke: smoke-main
	$(LAUNCHER) ./smoke-main 2
standard-bounded: main
	$(LAUNCHER) ./main 1
clean:
	rm -f main smoke-main accuracy accuracy-sanitize
.PHONY: check check-standard-samples run smoke standard-bounded clean
