# Build:  make            (Linux / GCC)
# macOS:  brew install libomp && make OMP="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" \
#                                     LDLIBS="-L$(brew --prefix libomp)/lib -lomp -lm"
CC     ?= cc
CFLAGS ?= -O3 -std=gnu11 -Wall -Wextra
OMP    ?= -fopenmp
LDLIBS ?= -lm

SRC  = src/su2.c src/random.c src/lattice.c src/update.c
OBJ  = $(SRC:.c=.o)

all: su2

su2: $(OBJ) src/main.o
	$(CC) $(CFLAGS) $(OMP) -o $@ $^ $(LDLIBS) $(if $(findstring Xpreprocessor,$(OMP)),,$(OMP))

test_su2: $(OBJ) tests/test_su2.o
	$(CC) $(CFLAGS) $(OMP) -o $@ $^ $(LDLIBS) $(if $(findstring Xpreprocessor,$(OMP)),,$(OMP))

%.o: %.c src/*.h
	$(CC) $(CFLAGS) $(OMP) -Isrc -c -o $@ $<

test: test_su2
	OMP_NUM_THREADS=2 ./test_su2

clean:
	rm -f src/*.o tests/*.o su2 test_su2

.PHONY: all test clean
