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
run: main
	$(LAUNCHER) ./main TEM27623/TEM27623_M.mtx 100 0
smoke: main
	$(LAUNCHER) ./main smoke-cycle.mtx 100 1
check: accuracy
	./accuracy
check-standard: accuracy
	./accuracy TEM27623/TEM27623_M.mtx
fetch-data:
	curl -fL --max-time 60 -o TEM27623-data.tar.gz https://suitesparse-collection-website.herokuapp.com/MM/Guettel/TEM27623.tar.gz
	tar -xzf TEM27623-data.tar.gz TEM27623/TEM27623_M.mtx
clean:
	rm -f main accuracy accuracy-sanitize
.PHONY: run smoke check check-standard fetch-data clean
