# Builds the compiled C/SIMD core next to the Python package: beam/libbeam.so
#   make
#   make FFTW_INC=-I/path/include FFTW_LIB="-L/path/lib -lfftw3f -lfftw3"
CC       ?= gcc
CFLAGS   ?= -O3 -march=native -fno-math-errno -fno-trapping-math -std=gnu11 -fopenmp -fPIC -Wall -Wextra
FFTW_INC ?=
FFTW_LIB ?= -lfftw3f -lfftw3
SRC      = beam/src/beam_core.c
HDR      = beam/src/beam_simd.inc

beam/libbeam.so: $(SRC) $(HDR)
	$(CC) $(CFLAGS) $(FFTW_INC) -Ibeam/src -shared $(SRC) -o $@ $(FFTW_LIB) -lm

test: beam/libbeam.so
	python3 -B tests/test_core.py
	python3 -B tests/test_regressions.py
	python3 -B tests/test_system.py
	python3 -B tests/test_extensions.py

clean:
	rm -f beam/libbeam.so beam/_core*.so
.PHONY: test clean
