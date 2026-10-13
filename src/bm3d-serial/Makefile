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
all: main
main: main.cpp bm3d.h transforms.h Makefile
	$(CXX) $(CXXFLAGS) main.cpp -o $@ -lpng
smoke-main: main.cpp bm3d.h transforms.h Makefile
	$(CXX) $(CXXFLAGS) -DBM3D_REPEAT=1 main.cpp -o $@ -lpng
run: main
	$(LAUNCHER) ./main noised-bufferfly-20.png denoised.png 20 color bufferfly.png
smoke: smoke-main
	$(LAUNCHER) ./smoke-main noised-bufferfly-20.png smoke.png 20 color bufferfly.png
verify: verify.cpp bm3d.h transforms.h Makefile
	$(CXX) $(CXXFLAGS) verify.cpp -o $@ -lpng
check: verify
	$(LAUNCHER) ./verify
fixtures: verify
	$(LAUNCHER) ./verify --fixtures
verify-full: verify_full.cpp verify.cpp bm3d.h transforms.h Makefile
	$(CXX) $(CXXFLAGS) verify_full.cpp -o $@ -lpng
check-full: verify-full
	$(LAUNCHER) ./verify-full
source-fp32-golden: verify_source_fp32.cpp source_fp32_bodies.h ../bm3d-cuda/params.hpp ../bm3d-cuda/CImg.h Makefile
	$(CXX) $(CXXFLAGS) verify_source_fp32.cpp -o $@ -lpng
check-source-fp32: source-fp32-golden
	python3 audit_source_fp32.py
	$(LAUNCHER) ./source-fp32-golden
compare-source-fp32: compare_source_fp32.cpp bm3d.h transforms.h Makefile
	$(CXX) $(CXXFLAGS) compare_source_fp32.cpp -o $@ -lpng
clean:
	rm -f main smoke-main verify verify-full verify-sanitize source-fp32-golden compare-source-fp32 source-fp32-sanitize
.PHONY: all run smoke check fixtures check-full check-source-fp32 clean
