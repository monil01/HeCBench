CXX = g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS = $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra -Wpedantic
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.cpp crypto.h Makefile
	$(CXX) $(CXXFLAGS) main.cpp -o $@
hash_pass:
	ln -s ../bitcracker-cuda/hash_pass hash_pass
run: main hash_pass
	$(LAUNCHER) ./main -f ./hash_pass/img_win8_user_hash.txt -d ./hash_pass/user_passwords_60000.txt -b 60000
smoke: main
	$(LAUNCHER) ./main --self-test
accuracy: main
	python3 oracle.py
clean:
	rm -f main
.PHONY: run smoke accuracy clean
