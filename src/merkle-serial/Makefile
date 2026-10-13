CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
VERIFY ?= no
LAUNCHER ?=
CXXFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g -DDEBUG
endif
ifeq ($(VERIFY),yes)
CXXFLAGS += -DDEBUG
endif
main: main.cpp rescue.hpp constants.hpp
	$(CXX) $(CXXFLAGS) main.cpp -o $@
.PHONY: clean run smoke check
clean:
	rm -f main check_fields
run: main
	$(LAUNCHER) ./main
smoke: main
	$(LAUNCHER) ./main --smoke
check_fields: check_fields.cpp rescue.hpp constants.hpp
	$(CXX) $(CXXFLAGS) check_fields.cpp -o $@
check: main check_fields
	python3 check.py ./main
