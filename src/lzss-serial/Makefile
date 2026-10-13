CXX ?= g++
OPTIMIZE ?= yes
DEBUG ?= no
LAUNCHER ?=
CXXFLAGS := $(EXTRA_CFLAGS) -std=c++17 -Wall -Wextra
ifeq ($(OPTIMIZE),yes)
CXXFLAGS += -O3
endif
ifeq ($(DEBUG),yes)
CXXFLAGS += -g
endif
main: main.cpp
	$(CXX) $(CXXFLAGS) $< -o $@
run: main
	$(LAUNCHER) ./main -i QCLOUDf48.bin.f32.errctrl.1e-3
check: main
	python3 verify.py
smoke: main
	python3 verify.py --smoke
fetch:
	curl --fail -L -o QCLOUDf48.bin.f32.errctrl.1e-3 https://raw.githubusercontent.com/hpdps-group/ICS23-GPULZ/314d6cfcfc6c8dbd5ee173859b672528f29d31ab/QCLOUDf48.bin.f32.errctrl.1e-3
	sha256sum -c dataset.sha256
clean:
	rm -f main
.PHONY: run check smoke fetch clean
