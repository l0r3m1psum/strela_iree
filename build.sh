#!/bin/sh

# TODO(Diego): A test.sh should contain the cmake or ctest lines.

set -e

cmake --build build_compiler --target install

cmake --build build_runtime
