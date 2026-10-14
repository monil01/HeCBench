CXX = g++
CC = gcc
CPPFLAGS += -Imeschach_lib -DOUTPUT
CXXFLAGS ?= -O3 -std=c++17 -Wall -ffp-contract=off
CFLAGS ?= -O3 -std=gnu89 -ffp-contract=off
LDLIBS += -lm
sources = track_ellipse_gpu.c misc_math.c find_ellipse.c avilib.c track_ellipse.c detect_main.c
objects = $(sources:.c=.o)
matrix_sources = copy err matrixio memory vecop matop pxop submat init otherio machine matlab ivecop version meminfo memstat lufactor bkpfacto chfactor qrfactor solve hsehldr givens update norm hessen symmeig schur svd fft mfunc bdfactor sparse sprow sparseio spchfctr splufctr spbkp spswap iter0 itersym iternsym zmachine zcopy zmatio zmemory zvecop zmatop znorm zfunc zlufctr zsolve zmatlab zhsehldr zqrfctr zgivens zhessen zschur
matrix_objects = $(addprefix .build/matrix/,$(addsuffix .o,$(matrix_sources)))
.PHONY: all run clean
all: main
main: $(objects) .build/meschach.a
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $^ $(LDLIBS)
%.o: %.c
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@
.build/matrix/%.o: meschach_lib/%.c
	mkdir -p .build/matrix
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -DANSI_C -c $< -o $@
.build/meschach.a: $(matrix_objects)
	$(AR) rcs $@ $^
detect_main.o: kernel_GICOV.h kernel_dilated.h
track_ellipse_gpu.o: kernel_IMGVF.h
$(objects): track_ellipse.h find_ellipse.h misc_math.h avilib.h meschach_lib/matrix.h
run: main
	./main ../data/leukocyte/testfile.avi 100
clean:
	$(RM) main $(objects) .build/meschach.a $(matrix_objects)
