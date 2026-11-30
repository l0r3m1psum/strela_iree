#!/bin/sh

set -e

cmake --build build_compiler --target install

cmake --build build_runtime

ctest --test-dir build_compiler -R estela/ --output-on-failure "$@"
