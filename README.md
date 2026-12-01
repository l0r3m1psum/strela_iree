# Estela a compiler for [STRELA](https://arxiv.org/abs/2404.12503)

Remember to download the bitstream, driver and library to the FPGA!

The STRELA IR and the FlatBuffers schema need to stay in sync!

It may be necessary to append ` -- -l $(($(nproc) / 2))` to the `cmake --build`
and `-j $(($(nproc) / 2))` to the `ctest` commands to avoid the WSL VM using
too much memory `VmmemWSL` and `hv_balloon` start trashing the drive that host
the VM hard disk and this slows things down to a crawl. Setting `swap=2GB` in
`%UserProfile%\.wslconfig` should make it so that when too much swap is used
things start to fail instead of hanging.

```
# To build IREE
sudo apt install cmake ninja-build clang lld libstdc++-13-dev-armhf-cross

# To build tosa-converter-for-tflite

sudo apt install python3-venv

# from https://bazel.build/install/ubuntu#add-dis-uri
sudo apt install apt-transport-https curl gnupg -y
curl -fsSL https://releases.bazel.build/bazel-release.pub.gpg | gpg --dearmor >bazel-archive-keyring.gpg
sudo mv bazel-archive-keyring.gpg /usr/share/keyrings
echo "deb [arch=amd64 signed-by=/usr/share/keyrings/bazel-archive-keyring.gpg] https://storage.googleapis.com/bazel-apt stable jdk1.8" | sudo tee /etc/apt/sources.list.d/bazel.list

sudo apt update && sudo apt install bazel-7.4.1
```

# Compiler phases reference

```
--compile-to=<value>         - Compilation phase to run up until before emitting output.
  =start                     -   Entry point to the compilation pipeline.
  =input                     -   Performs input processing and lowering into core IREE input dialects (linalg/etc).
  =abi                       -   Adjusts program ABI for the specified execution environment.
  =preprocessing             -   Compiles up to the `preprocessing` specified
  =global-optimization       -   Compiles up to global optimization.
  =dispatch-creation         -   Compiles up to dispatch creation.
  =flow                      -   Compiles up to the `flow` dialect.
  =stream                    -   Compiles up to the `stream` dialect.
  =executable-sources        -   Compiles up to just before `hal.executable`s are configured, excluding codegen.
  =executable-configurations -   Compiles up to just before `hal.executable`s are translated, including selection of translation strategies for codegen.
  =executable-targets        -   Compiles up to translated `hal.executable`s, including codegen.
  =hal                       -   Compiles up to the `hal` dialect, including codegen.
  =vm                        -   Compiles up to the `vm` dialect.
  =end                       -   Complete the full compilation pipeline.
```

The codegen of the compiler for a custom architecture runs between
executable-configurations and exebutable-targets.

# TODO

Some tests are useless or redundant now and they should be removed, the models
from MLPerf Tiny should be used to show/test the things the redundant test do.

Compilation should be invariant to the flags below and similar ones
```
--iree-hal-indirect-command-buffers={true,false}
--iree-execution-model={async-internal,async-external}
--iree-hal-link-executables={true,false}
--iree-llvmcpu-link-embedded={true,false}
```
A LIT test should to compile with all options disabled and enabled.

Make a `backend.mlir` LIT test that shows how Estela backend works.

There should be a test that validated that (up to a certain point) and MxN
STRELA is supported.
