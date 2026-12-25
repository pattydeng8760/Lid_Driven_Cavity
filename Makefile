# OpenMP cavity momentum kernel. Use make, make clean or make RARRAY_DIR=/path/to/include
RARRAY_DIR ?= $(HOME)/.local/rarray/include
CPPFLAGS += -I$(RARRAY_DIR)
CXXFLAGS ?= -O3 -std=c++17
OMPFLAGS ?= -fopenmp

ifeq ($(shell uname),Darwin)
CXX = clang++
OMP_DIR ?= $(if $(wildcard $(HOME)/miniforge3/include/omp.h),$(HOME)/miniforge3,/opt/homebrew/opt/libomp)
CPPFLAGS += -isysroot $(shell xcrun --show-sdk-path) -idirafter $(OMP_DIR)/include
OMPFLAGS = -Xpreprocessor -fopenmp
LDLIBS += -L$(OMP_DIR)/lib -Wl,-rpath,$(OMP_DIR)/lib -lomp
endif

TARGET = cavity_core/stencil.so
OBJECT = cavity_core/stencil.o

.PHONY: all clean
all: $(TARGET)

$(TARGET): $(OBJECT)
	$(CXX) $(CPPFLAGS) $(OMPFLAGS) -shared $< $(LDLIBS) -o $@

$(OBJECT): cavity_core/stencil.cpp cavity_core/stencil.h Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(OMPFLAGS) -fPIC -c $< -o $@

clean:
	rm -f $(OBJECT) $(TARGET)
