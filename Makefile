CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -Iinclude

.PHONY: all bench lib test clean

all: bench lib

bench: src/quditstim_v01.cpp include/quditstim_core.hpp
	$(CXX) $(CXXFLAGS) -DQUDITSTIM_BUILD_CLI src/quditstim_v01.cpp -o quditstim_bench

lib: src/quditstim_v01.cpp include/quditstim_core.hpp
	$(CXX) $(CXXFLAGS) -fPIC -shared src/quditstim_v01.cpp -o libquditstim.so

test: lib
	python3 tests/test_quditstim.py

clean:
	rm -f quditstim_bench libquditstim.so quditstim_bench.exe quditstim.dll
