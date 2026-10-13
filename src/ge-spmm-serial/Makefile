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
accuracy: accuracy.cpp main.cpp
	$(CXX) $(CXXFLAGS) accuracy.cpp -o $@
check: accuracy
	./accuracy
check-standard: accuracy
	./accuracy data/snap/amazon0302/amazon0302.mtx
run: main
	$(LAUNCHER) ./main data/snap/amazon0302/amazon0302.mtx 8 1000
smoke: main
	$(LAUNCHER) ./main smoke-general.mtx 3 2
	$(LAUNCHER) ./main smoke-symmetric.mtx 8 2
	$(LAUNCHER) ./main smoke-long-row.mtx 3 2
standard-bounded: main
	$(LAUNCHER) ./main data/snap/amazon0302/amazon0302.mtx 8 1
fetch-data:
	mkdir -p data/snap
	curl -fL --max-time 60 -o data/amazon0302.tar.gz https://sparse.tamu.edu/MM/SNAP/amazon0302.tar.gz
	tar -xzf data/amazon0302.tar.gz -C data/snap amazon0302/amazon0302.mtx
clean:
	rm -f main accuracy accuracy-sanitize
.PHONY: check check-standard run smoke standard-bounded fetch-data clean
