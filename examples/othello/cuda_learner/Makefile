# See build.sh, which sets SITE (the venv's CUDA files) and OUT.
NVCC := $(SITE)/bin/nvcc
FLAGS := -std=c++20 -O3 -I$(SITE)/include
GPU := $(FLAGS) -arch=sm_120 -Xcompiler -Wall
LIBS := $(SITE)/lib/libcublas.so.13 $(SITE)/lib/libcudart.so.13 \
        /usr/lib/x86_64-linux-gnu/libzstd.so.1 -lz -lpthread -Wl,-rpath,$(SITE)/lib
COMMON := $(OUT)/train.o $(OUT)/export.o $(OUT)/host.o $(OUT)/params.o $(OUT)/io.o

all: $(OUT)/learner $(OUT)/tests $(OUT)/bench

$(OUT)/%.o: %.cu $(wildcard *.h)
	$(NVCC) $(GPU) -c $< -o $@
$(OUT)/%.o: %.cpp $(wildcard *.h)
	g++ $(FLAGS) -Wall -c $< -o $@
$(OUT)/learner $(OUT)/tests $(OUT)/bench: $(OUT)/%: $(COMMON) $(OUT)/%.o
	g++ $^ -o $@ $(LIBS)
